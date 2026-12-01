use base64::{Engine, engine::general_purpose::STANDARD};
use google_cloud_aiplatform_v1::model::{Content, FunctionCall, Part};
use rig_core::{
    OneOrMany,
    completion::CompletionError,
    message::{AssistantContent, ReasoningContent, SignedPart},
};
use std::collections::{HashMap, VecDeque};

fn invalid(reason: &str) -> CompletionError {
    CompletionError::RequestError(reason.to_owned().into())
}

#[derive(Default)]
struct Signatures {
    text: VecDeque<(usize, usize, usize, String)>,
    replayed_calls: usize,
    calls: HashMap<String, String>,
}

impl Signatures {
    fn collect(content: &OneOrMany<AssistantContent>) -> Result<Self, CompletionError> {
        let mut signatures = Self::default();
        for item in content.iter() {
            if let AssistantContent::Reasoning(reasoning) = item {
                for meta in &reasoning.content {
                    if let ReasoningContent::PartSignature { target, signature } = meta {
                        match target {
                            SignedPart::Text {
                                start_byte,
                                end_byte,
                                preceding_calls,
                            } => signatures.text.push_back((
                                *start_byte,
                                *end_byte,
                                *preceding_calls,
                                signature.clone(),
                            )),
                            SignedPart::ToolCall { id } => {
                                if signatures
                                    .calls
                                    .insert(id.clone(), signature.clone())
                                    .is_some()
                                {
                                    return Err(invalid("duplicate Vertex tool signature"));
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(signatures)
    }

    fn flush_text(
        &mut self,
        buffer: &mut String,
        offset: &mut usize,
        parts: &mut Vec<Part>,
    ) -> Result<(), CompletionError> {
        let end = *offset + buffer.len();
        let mut cursor = *offset;
        while self.text.front().is_some_and(|(start, stop, calls, _)| {
            *stop <= end && (start != stop || *calls <= self.replayed_calls)
        }) {
            let (start, stop, _, signature) = self
                .text
                .pop_front()
                .ok_or_else(|| invalid("missing Vertex text signature"))?;
            if start < cursor || stop < start {
                return Err(invalid("overlapping Vertex text signature"));
            }
            let prefix = buffer
                .get(cursor - *offset..start - *offset)
                .ok_or_else(|| invalid("invalid Vertex text signature boundary"))?;
            let text = buffer
                .get(start - *offset..stop - *offset)
                .ok_or_else(|| invalid("invalid Vertex text signature boundary"))?;
            if !prefix.is_empty() {
                parts.push(Part::new().set_text(prefix));
            }
            parts.push(signed(Part::new().set_text(text), Some(&signature))?);
            cursor = stop;
        }
        if let Some(tail) = buffer.get(cursor - *offset..)
            && !tail.is_empty()
        {
            parts.push(Part::new().set_text(tail));
        }
        *offset = end;
        buffer.clear();
        Ok(())
    }
}

fn signed(part: Part, signature: Option<&str>) -> Result<Part, CompletionError> {
    match signature {
        Some(sig) => Ok(part.set_thought_signature(
            STANDARD
                .decode(sig)
                .map_err(|_| invalid("invalid Vertex signature encoding"))?,
        )),
        None => Ok(part),
    }
}

pub(super) fn assistant(content: OneOrMany<AssistantContent>) -> Result<Content, CompletionError> {
    let mut signatures = Signatures::collect(&content)?;
    let mut text = String::new();
    let mut offset = 0;
    let mut parts = Vec::new();
    for item in content {
        match item {
            AssistantContent::Text(t) => text.push_str(&t.text),
            AssistantContent::ToolCall(call) => {
                signatures.flush_text(&mut text, &mut offset, &mut parts)?;
                signatures.replayed_calls += 1;
                let mut wire = serde_json::Map::new();
                wire.insert("name".into(), call.function.name.into());
                wire.insert("args".into(), call.function.arguments);
                if let Some(id) = call.call_id {
                    wire.insert("id".into(), id.into());
                }
                let function: FunctionCall = serde_json::from_value(wire.into())?;
                let projected = signatures.calls.remove(&call.id);
                if let (Some(a), Some(b)) = (&projected, &call.signature)
                    && a != b
                {
                    return Err(invalid("conflicting Vertex tool signatures"));
                }
                parts.push(signed(
                    Part::new().set_function_call(function),
                    projected.or(call.signature).as_deref(),
                )?);
            }
            AssistantContent::Reasoning(r) => {
                for item in r.content {
                    match item {
                        ReasoningContent::PartSignature { .. } => {}
                        ReasoningContent::Text {
                            text: thought,
                            signature,
                        } => {
                            signatures.flush_text(&mut text, &mut offset, &mut parts)?;
                            parts.push(signed(
                                Part::new().set_text(thought).set_thought(true),
                                signature.as_deref(),
                            )?);
                        }
                        _ => return Err(invalid("unsupported Vertex reasoning content")),
                    }
                }
            }
            _ => return Err(invalid("unsupported Vertex assistant content")),
        }
    }
    signatures.flush_text(&mut text, &mut offset, &mut parts)?;
    if !signatures.calls.is_empty() || !signatures.text.is_empty() {
        return Err(invalid("Vertex signature has no matching message part"));
    }
    Ok(Content::new().set_role("model").set_parts(parts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::completion_response::assistant_parts;

    #[test]
    fn empty_signature_stays_on_its_side_of_a_call() {
        let call = Part::new().set_function_call(
            FunctionCall::new()
                .set_name("lookup")
                .set_args(serde_json::Map::new()),
        );
        let empty = Part::new().set_text("").set_thought_signature(vec![97]);
        for parts in [
            vec![call.clone(), empty.clone()],
            vec![empty.clone(), call.clone()],
            vec![Part::new().set_text("x"), call, empty],
        ] {
            let mut bytes = 0;
            let mut calls = 0;
            let mut projected: Vec<_> = parts
                .iter()
                .flat_map(|p| assistant_parts(p, &mut bytes, &mut calls).unwrap())
                .collect();
            // OpenAI-compatible history projects reasoning metadata before tool calls.
            projected.sort_by_key(|item| !matches!(item, AssistantContent::Reasoning(_)));
            let replay = assistant(OneOrMany::many(projected).unwrap()).unwrap();
            assert_eq!(
                serde_json::to_value(replay.parts).unwrap(),
                serde_json::to_value(parts).unwrap()
            );
        }
    }
}
