//! Vertex GenerateContent over SSE. The Google SDK owns request and response types and ADC.
use crate::completion::CompletionModel;
use crate::types::{
    completion_request::VertexCompletionRequest,
    completion_response::{assistant_parts, vertex_usage},
};
use eventsource_stream2::Eventsource;
use futures::StreamExt;
use google_cloud_aiplatform_v1::model::{GenerateContentResponse, candidate::FinishReason};
use google_cloud_auth::credentials::CacheableResource;
use rig_core::completion::{CompletionError, CompletionRequest, GetTokenUsage, Usage};
use rig_core::message::AssistantContent;
use rig_core::streaming::{RawStreamingChoice, RawStreamingToolCall, StreamingCompletionResponse};
use serde::{Deserialize, Serialize};

/// Terminal metadata for the single requested candidate.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VertexStreamResponse {
    pub usage: Option<Usage>,
    pub finish_reason: Option<FinishReason>,
}

impl GetTokenUsage for VertexStreamResponse {
    fn token_usage(&self) -> Option<Usage> {
        self.usage
    }
}

#[derive(Default)]
struct StreamState {
    terminal: VertexStreamResponse,
    text_bytes: usize,
    calls: usize,
}

impl StreamState {
    fn chunk(
        &mut self,
        chunk: GenerateContentResponse,
    ) -> Result<Vec<RawStreamingChoice<VertexStreamResponse>>, CompletionError> {
        if let Some(usage) = chunk.usage_metadata.as_ref() {
            self.terminal.usage = Some(vertex_usage(usage)?);
        }
        let mut choices = Vec::new();
        if !chunk.response_id.is_empty() {
            choices.push(RawStreamingChoice::MessageId(chunk.response_id));
        }
        if let Some(candidate) = chunk.candidates.into_iter().next() {
            if candidate.finish_reason != FinishReason::Unspecified {
                self.terminal.finish_reason = Some(candidate.finish_reason);
            }
            if let Some(content) = candidate.content {
                for part in content.parts {
                    for item in assistant_parts(&part, &mut self.text_bytes, &mut self.calls)? {
                        match item {
                            AssistantContent::Text(text) => {
                                choices.push(RawStreamingChoice::Message(text.text))
                            }
                            AssistantContent::Reasoning(reasoning) => {
                                for content in reasoning.content {
                                    choices.push(RawStreamingChoice::Reasoning {
                                        id: reasoning.id.clone(),
                                        content,
                                    });
                                }
                            }
                            AssistantContent::ToolCall(call) => {
                                let mut raw = RawStreamingToolCall::new(
                                    call.id,
                                    call.function.name,
                                    call.function.arguments,
                                )
                                .with_signature(call.signature);
                                raw.call_id = call.call_id;
                                choices.push(RawStreamingChoice::ToolCall(raw));
                            }
                            _ => return Err(provider_error("invalid Vertex response content")),
                        }
                    }
                }
            }
        }
        Ok(choices)
    }
}

fn provider_error(message: impl std::fmt::Display) -> CompletionError {
    CompletionError::ProviderError(message.to_string())
}

pub(crate) async fn post(
    model: &CompletionModel,
    method: &str,
    body: &impl Serialize,
) -> Result<reqwest::Response, CompletionError> {
    let client = &model.client;
    let host = if client.location() == "global" {
        "aiplatform.googleapis.com".to_owned()
    } else {
        format!("{}-aiplatform.googleapis.com", client.location())
    };
    if !client
        .location()
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return Err(provider_error("invalid Vertex location"));
    }
    let mut url =
        reqwest::Url::parse("https://aiplatform.googleapis.com").map_err(provider_error)?;
    url.set_host(Some(&host)).map_err(provider_error)?;
    url.path_segments_mut()
        .map_err(|_| provider_error("invalid Vertex endpoint"))?
        .extend([
            "v1",
            "projects",
            client.project(),
            "locations",
            client.location(),
            "publishers",
            "google",
            "models",
            &format!("{}:{method}", model.model),
        ]);
    if method == "streamGenerateContent" {
        url.query_pairs_mut().append_pair("alt", "sse");
    }
    let CacheableResource::New { data: headers, .. } = client
        .credentials
        .headers(Default::default())
        .await
        .map_err(provider_error)?
    else {
        return Err(provider_error("Vertex credentials returned no headers"));
    };
    let response = client
        .http
        .post(url)
        .headers(headers)
        .json(body)
        .send()
        .await
        .map_err(provider_error)?;
    if !response.status().is_success() {
        return Err(rig_core::http_client::Error::Status {
            status: response.status(),
            retry_after_secs: response
                .headers()
                .get("retry-after")
                .and_then(|h| h.to_str().ok())
                .and_then(|v| v.parse().ok()),
            message: "Vertex prediction request failed".into(),
        }
        .into());
    }
    Ok(response)
}

pub(crate) async fn stream(
    model: &CompletionModel,
    request: CompletionRequest,
) -> Result<StreamingCompletionResponse<VertexStreamResponse>, CompletionError> {
    let body = VertexCompletionRequest(&request).generate_content()?;
    let response = post(model, "streamGenerateContent", &body).await?;
    let mut events = response.bytes_stream().eventsource();
    let output = async_stream::try_stream! {
        let mut state = StreamState::default();
        while let Some(event) = events.next().await {
            let data = event.map_err(provider_error)?.data;
            if data.trim().is_empty() { continue; }
            for choice in state.chunk(serde_json::from_str(&data)?)? {
                yield choice;
            }
        }
        if state.terminal.finish_reason.is_none() {
            Err(provider_error("Vertex stream ended without a finish reason"))?;
        }
        yield RawStreamingChoice::FinalResponse(state.terminal);
    };
    Ok(StreamingCompletionResponse::stream(Box::pin(output)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::message::RigMessage;
    use rig_core::{
        OneOrMany,
        message::{Message, Reasoning},
    };
    use serde_json::json;

    #[test]
    fn replay_restores_parallel_ids_and_empty_signature_only_text_part() {
        let parts = json!([
            {"functionCall":{"id":"call-a","name":"lookup","args":{"key":"a"}},"thoughtSignature":"YQ=="},
            {"functionCall":{"id":"call-b","name":"lookup","args":{"key":"b"}}},
            {"text":"Résumé"},
            {"text":"","thoughtSignature":"Yg=="}
        ]);
        let frame = json!({"candidates":[{"content":{"role":"model","parts":parts},"finishReason":"STOP"}]});
        let mut state = StreamState::default();
        let mut content = Vec::new();
        for event in state.chunk(serde_json::from_value(frame).unwrap()).unwrap() {
            match event {
                RawStreamingChoice::Message(text) => content.push(AssistantContent::text(text)),
                RawStreamingChoice::ToolCall(call) => {
                    content.push(AssistantContent::ToolCall(call.into()))
                }
                RawStreamingChoice::Reasoning { content: meta, .. } => {
                    let mut r = Reasoning::new("");
                    r.content = vec![meta];
                    content.push(AssistantContent::Reasoning(r));
                }
                _ => panic!("unexpected stream event"),
            }
        }
        let native: google_cloud_aiplatform_v1::model::Content = RigMessage(Message::Assistant {
            id: None,
            content: OneOrMany::many(content).unwrap(),
        })
        .try_into()
        .unwrap();
        assert_eq!(serde_json::to_value(native).unwrap()["parts"], parts);
        assert!(state.terminal.token_usage().is_none());
        state.chunk(serde_json::from_value(json!({"usageMetadata":{"promptTokenCount":8,"cachedContentTokenCount":4,"candidatesTokenCount":5,"thoughtsTokenCount":2,"totalTokenCount":15}})).unwrap()).unwrap();
        let usage = state.terminal.token_usage().unwrap();
        assert_eq!(
            (
                usage.input_tokens,
                usage.cached_input_tokens,
                usage.output_tokens,
                usage.reasoning_tokens
            ),
            (8, 4, 7, 2)
        );
    }
}
