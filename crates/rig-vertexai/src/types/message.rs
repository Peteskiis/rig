use base64::{Engine, engine::general_purpose::STANDARD};
use google_cloud_aiplatform_v1 as vertexai;
use rig_core::completion::CompletionError;
use rig_core::message::{
    DocumentSourceKind, Message, MimeType, Text, ToolResult, ToolResultContent, UserContent,
};

pub struct RigMessage(pub Message);

impl TryFrom<RigMessage> for vertexai::model::Content {
    type Error = CompletionError;

    fn try_from(value: RigMessage) -> Result<Self, Self::Error> {
        match value.0 {
            Message::System { .. } => Err(CompletionError::ProviderError(
                "System messages must be sent via Vertex AI system_instruction".to_string(),
            )),
            Message::User { content } => {
                let parts: Result<Vec<vertexai::model::Part>, _> = content
                    .into_iter()
                    .map(|user_content| match user_content {
                        UserContent::Text(Text { text }) => {
                            Ok(vertexai::model::Part::new().set_text(text))
                        }
                        UserContent::Image(image) => inline(image.data, image.media_type),
                        UserContent::Document(document) => {
                            inline(document.data, document.media_type)
                        }
                        UserContent::ToolResult(result) => tool_response(result),
                        _ => Err(CompletionError::RequestError(
                            "unsupported Vertex user content".into(),
                        )),
                    })
                    .collect();

                let parts = parts?;
                Ok(vertexai::model::Content::new()
                    .set_role("user")
                    .set_parts(parts))
            }
            Message::Assistant { content, .. } => super::assistant::assistant(content),
        }
    }
}

fn inline<T: MimeType>(
    source: DocumentSourceKind,
    media: Option<T>,
) -> Result<vertexai::model::Part, CompletionError> {
    let mime = media
        .ok_or_else(|| CompletionError::RequestError("Vertex media type is required".into()))?;
    let bytes = match source {
        DocumentSourceKind::Base64(data) => STANDARD
            .decode(data)
            .map_err(|_| CompletionError::RequestError("invalid base64 for Vertex media".into()))?,
        DocumentSourceKind::Raw(data) => data,
        DocumentSourceKind::String(text) => text.into_bytes(),
        DocumentSourceKind::Url(url) => {
            return Ok(vertexai::model::Part::new().set_file_data(
                vertexai::model::FileData::new()
                    .set_file_uri(url)
                    .set_mime_type(mime.to_mime_type()),
            ));
        }
        _ => {
            return Err(CompletionError::RequestError(
                "unsupported Vertex media source".into(),
            ));
        }
    };
    Ok(vertexai::model::Part::new().set_inline_data(
        vertexai::model::Blob::new()
            .set_mime_type(mime.to_mime_type())
            .set_data(bytes),
    ))
}

fn tool_response(result: ToolResult) -> Result<vertexai::model::Part, CompletionError> {
    let mut text = Vec::new();
    let mut media = Vec::new();
    for item in result.content {
        match item {
            ToolResultContent::Text(t) => text.push(serde_json::Value::String(t.text)),
            ToolResultContent::Image(image) => media.push(inline(image.data, image.media_type)?),
        }
    }
    let output = if text.len() == 1 {
        text.remove(0)
    } else {
        serde_json::Value::Array(text)
    };
    let mut wire = serde_json::Map::new();
    wire.insert("name".into(), result.id.into());
    wire.insert("response".into(), serde_json::json!({"output":output}));
    if let Some(id) = result.call_id {
        wire.insert("id".into(), id.into());
    }
    if !media.is_empty() {
        wire.insert("parts".into(), serde_json::to_value(media)?);
    }
    Ok(
        vertexai::model::Part::new().set_function_response(serde_json::from_value::<
            vertexai::model::FunctionResponse,
        >(wire.into())?),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use google_cloud_aiplatform_v1 as vertexai;
    use rig_core::OneOrMany;
    use rig_core::message::{AssistantContent, Message, Text, ToolResult, ToolResultContent};

    #[test]
    fn test_user_text_message_conversion() {
        let message = Message::User {
            content: OneOrMany::one(rig_core::message::UserContent::Text(Text {
                text: "Hello".to_string(),
            })),
        };

        let rig_message = RigMessage(message);
        let vertex_content: Result<vertexai::model::Content, _> = rig_message.try_into();

        assert!(vertex_content.is_ok());
        let content = vertex_content.unwrap();
        assert_eq!(content.role.as_str(), "user");
        assert_eq!(content.parts.len(), 1);
        assert_eq!(content.parts[0].text(), Some(&"Hello".to_string()));
    }

    #[test]
    fn test_assistant_text_message_conversion() {
        let message = Message::Assistant {
            id: None,
            content: OneOrMany::one(AssistantContent::Text(Text {
                text: "Hi there".to_string(),
            })),
        };

        let rig_message = RigMessage(message);
        let vertex_content: Result<vertexai::model::Content, _> = rig_message.try_into();

        assert!(vertex_content.is_ok());
        let content = vertex_content.unwrap();
        assert_eq!(content.role.as_str(), "model");
        assert_eq!(content.parts.len(), 1);
        assert_eq!(content.parts[0].text(), Some(&"Hi there".to_string()));
    }

    #[test]
    fn test_assistant_tool_call_message_conversion() {
        use rig_core::message::{ToolCall, ToolFunction};
        let tool_call = ToolCall::new(
            "add".to_string(),
            ToolFunction::new(
                "add".to_string(),
                serde_json::json!({
                    "x": 5,
                    "y": 3
                }),
            ),
        );

        let message = Message::Assistant {
            id: None,
            content: OneOrMany::one(AssistantContent::ToolCall(tool_call)),
        };

        let rig_message = RigMessage(message);
        let vertex_content: Result<vertexai::model::Content, _> = rig_message.try_into();

        assert!(vertex_content.is_ok());
        let content = vertex_content.unwrap();
        assert_eq!(content.role.as_str(), "model");
        assert_eq!(content.parts.len(), 1);

        let function_call = content.parts[0].function_call();
        assert!(function_call.is_some());
        let function_call = function_call.unwrap();
        assert_eq!(function_call.name.as_str(), "add");
    }

    #[test]
    fn test_user_tool_result_message_conversion() {
        let tool_result = ToolResult {
            id: "add".to_string(),
            call_id: None,
            content: OneOrMany::one(ToolResultContent::Text(Text {
                text: "8".to_string(),
            })),
        };

        let message = Message::User {
            content: OneOrMany::one(rig_core::message::UserContent::ToolResult(tool_result)),
        };

        let rig_message = RigMessage(message);
        let vertex_content: Result<vertexai::model::Content, _> = rig_message.try_into();

        assert!(vertex_content.is_ok());
        let content = vertex_content.unwrap();
        assert_eq!(content.role.as_str(), "user");
        assert_eq!(content.parts.len(), 1);

        let function_response = content.parts[0].function_response();
        assert!(function_response.is_some());
        let function_response = function_response.unwrap();
        assert_eq!(function_response.name.as_str(), "add");
    }
}
