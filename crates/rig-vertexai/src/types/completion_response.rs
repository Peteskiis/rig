use base64::{Engine, engine::general_purpose::STANDARD};
use google_cloud_aiplatform_v1 as vertexai;
use rig_core::OneOrMany;
use rig_core::completion::{CompletionError, CompletionResponse, Usage};
use rig_core::message::{AssistantContent, Reasoning, SignedPart, ToolCall, ToolFunction};
use serde::{Deserialize, Serialize};

#[derive(Clone, Serialize, Deserialize)]
pub struct VertexGenerateContentOutput(pub vertexai::model::GenerateContentResponse);

impl TryFrom<VertexGenerateContentOutput> for CompletionResponse<VertexGenerateContentOutput> {
    type Error = CompletionError;

    fn try_from(value: VertexGenerateContentOutput) -> Result<Self, Self::Error> {
        let response = &value.0;

        let candidate = response.candidates.first().ok_or_else(|| {
            CompletionError::ProviderError("No candidates in response".to_string())
        })?;

        let content = candidate
            .content
            .as_ref()
            .ok_or_else(|| CompletionError::ProviderError("No content in candidate".to_string()))?;

        let mut assistant_contents = Vec::new();

        let mut text_bytes = 0;
        let mut calls = 0;
        for part in &content.parts {
            assistant_contents.extend(assistant_parts(part, &mut text_bytes, &mut calls)?);
        }

        if assistant_contents.is_empty() {
            return Err(CompletionError::ProviderError(
                "No text or tool call content found in response".to_string(),
            ));
        }

        let choice = OneOrMany::many(assistant_contents).map_err(|e| {
            CompletionError::ProviderError(format!("Failed to create OneOrMany: {e}"))
        })?;

        let usage = response
            .usage_metadata
            .as_ref()
            .map(vertex_usage)
            .transpose()?
            .unwrap_or_default();

        Ok(CompletionResponse {
            choice,
            usage,
            message_id: (!response.response_id.is_empty()).then(|| response.response_id.clone()),
            raw_response: value,
        })
    }
}

pub(crate) fn assistant_parts(
    part: &vertexai::model::Part,
    text_bytes: &mut usize,
    calls: &mut usize,
) -> Result<Vec<AssistantContent>, CompletionError> {
    let signature =
        (!part.thought_signature.is_empty()).then(|| STANDARD.encode(&part.thought_signature));
    let (content, target) = if let Some(text) = part.text() {
        if part.thought {
            return Ok(vec![AssistantContent::Reasoning(
                Reasoning::new_with_signature(text, signature),
            )]);
        }
        let start_byte = *text_bytes;
        *text_bytes += text.len();
        (
            AssistantContent::text(text.clone()),
            SignedPart::Text {
                start_byte,
                end_byte: *text_bytes,
                preceding_calls: *calls,
            },
        )
    } else if let Some(call) = part.function_call() {
        if call.will_continue || !call.partial_args.is_empty() {
            return Err(CompletionError::ProviderError(
                "unexpected partial Vertex function call".into(),
            ));
        }
        // The generated SDK retains the newly introduced ID as an unknown JSON field.
        let wire = serde_json::to_value(call)?;
        let id = wire
            .get("id")
            .and_then(|id| id.as_str())
            .unwrap_or(&call.name)
            .to_owned();
        *calls += 1;
        let function = ToolFunction::new(
            call.name.clone(),
            serde_json::Value::Object(call.args.clone().unwrap_or_default()),
        );
        let mut tool = ToolCall::new(id.clone(), function).with_signature(signature.clone());
        if wire.get("id").is_some() {
            tool = tool.with_call_id(id.clone());
        }
        (
            AssistantContent::ToolCall(tool),
            SignedPart::ToolCall { id },
        )
    } else {
        return Err(CompletionError::ProviderError(
            "unsupported Vertex response part".into(),
        ));
    };
    let mut parts = vec![content];
    if let Some(signature) = signature {
        parts.push(AssistantContent::Reasoning(Reasoning::part_signature(
            target, signature,
        )));
    }
    Ok(parts)
}

pub(crate) fn vertex_usage(
    metadata: &vertexai::model::generate_content_response::UsageMetadata,
) -> Result<Usage, CompletionError> {
    let count = |value| {
        u64::try_from(value).map_err(|_| {
            CompletionError::ProviderError("Vertex returned a negative token count".to_owned())
        })
    };
    let reasoning_tokens = count(metadata.thoughts_token_count)?;
    Ok(Usage {
        input_tokens: count(metadata.prompt_token_count)?,
        cached_input_tokens: count(metadata.cached_content_token_count)?,
        cache_creation_input_tokens: 0,
        output_tokens: count(metadata.candidates_token_count)? + reasoning_tokens,
        reasoning_tokens,
        total_tokens: count(metadata.total_token_count)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use google_cloud_aiplatform_v1 as vertexai;
    use rig_core::OneOrMany;
    use rig_core::message::{AssistantContent, Text, ToolCall};

    fn create_text_response(text: &str) -> VertexGenerateContentOutput {
        let part = vertexai::model::Part::new().set_text(text.to_string());
        let content = vertexai::model::Content::new()
            .set_role("model")
            .set_parts([part]);
        let candidate = vertexai::model::Candidate::new()
            .set_content(content)
            .set_finish_reason(vertexai::model::candidate::FinishReason::Stop);
        let response = vertexai::model::GenerateContentResponse::new().set_candidates([candidate]);
        VertexGenerateContentOutput(response)
    }

    fn create_tool_call_response(
        function_name: &str,
        args: serde_json::Value,
    ) -> VertexGenerateContentOutput {
        let struct_args = match args {
            serde_json::Value::Object(map) => map,
            _ => panic!("Expected JSON object for Struct conversion"),
        };
        let function_call = vertexai::model::FunctionCall::new()
            .set_name(function_name.to_string())
            .set_args(struct_args);
        let part = vertexai::model::Part::new().set_function_call(function_call);
        let content = vertexai::model::Content::new()
            .set_role("model")
            .set_parts([part]);
        let candidate = vertexai::model::Candidate::new()
            .set_content(content)
            .set_finish_reason(vertexai::model::candidate::FinishReason::Stop);
        let response = vertexai::model::GenerateContentResponse::new().set_candidates([candidate]);
        VertexGenerateContentOutput(response)
    }

    #[test]
    fn test_text_response_conversion() {
        let vertex_output = create_text_response("Hello, world!");
        let completion_response: Result<CompletionResponse<VertexGenerateContentOutput>, _> =
            vertex_output.try_into();

        assert!(completion_response.is_ok());
        let response = completion_response.unwrap();
        assert_eq!(
            response.choice,
            OneOrMany::one(AssistantContent::Text(Text {
                text: "Hello, world!".to_string()
            }))
        );
    }

    #[test]
    fn test_tool_call_response_conversion() {
        let args = serde_json::json!({
            "x": 5,
            "y": 3
        });
        let vertex_output = create_tool_call_response("add", args.clone());
        let completion_response: Result<CompletionResponse<VertexGenerateContentOutput>, _> =
            vertex_output.try_into();

        assert!(completion_response.is_ok());
        let response = completion_response.unwrap();

        match response.choice.first() {
            AssistantContent::ToolCall(ToolCall { id, function, .. }) => {
                assert_eq!(id, "add");
                assert_eq!(function.name, "add");
                assert_eq!(function.arguments, args);
            }
            _ => panic!("Expected ToolCall"),
        }
    }

    #[test]
    fn test_usage_metadata_conversion() {
        let mut response = create_text_response("test").0;
        let usage_metadata = vertexai::model::generate_content_response::UsageMetadata::new()
            .set_prompt_token_count(10)
            .set_candidates_token_count(20)
            .set_cached_content_token_count(6)
            .set_thoughts_token_count(7)
            .set_total_token_count(37);
        response = response.set_usage_metadata(usage_metadata);

        let vertex_output = VertexGenerateContentOutput(response);
        let completion_response: Result<CompletionResponse<VertexGenerateContentOutput>, _> =
            vertex_output.try_into();

        assert!(completion_response.is_ok());
        let response = completion_response.unwrap();
        assert_eq!(response.usage.input_tokens, 10);
        assert_eq!(response.usage.cached_input_tokens, 6);
        assert_eq!(response.usage.reasoning_tokens, 7);
        assert_eq!(response.usage.output_tokens, 27);
        assert_eq!(response.usage.total_tokens, 37);
    }

    #[test]
    fn test_empty_response_error() {
        // Create a response with no candidates
        let response = vertexai::model::GenerateContentResponse::new();
        let vertex_output = VertexGenerateContentOutput(response);
        let completion_response: Result<CompletionResponse<VertexGenerateContentOutput>, _> =
            vertex_output.try_into();

        assert!(completion_response.is_err());
    }
}
