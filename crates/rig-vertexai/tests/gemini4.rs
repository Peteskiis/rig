//! Opt in with GOOGLE_CLOUD_PROJECT and ADC to exercise the actual provider transport.
use futures::StreamExt;
use rig_core::{
    OneOrMany,
    completion::{CompletionModel, CompletionRequest, GetTokenUsage, ToolDefinition},
    message::{AssistantContent, Message},
    prelude::CompletionClient,
};
use serde_json::json;

fn request(
    messages: Vec<Message>,
    tools: Vec<ToolDefinition>,
    level: &str,
) -> anyhow::Result<CompletionRequest> {
    Ok(CompletionRequest {
        model: None,
        preamble: None,
        chat_history: OneOrMany::many(messages)?,
        tools,
        documents: vec![],
        temperature: None,
        max_tokens: Some(1024),
        tool_choice: None,
        additional_params: Some(json!({"thinkingConfig":{"thinkingLevel":level}})),
        output_schema: None,
    })
}

#[tokio::test]
#[ignore = "calls Google Cloud using application default credentials"]
async fn hydrogen_parallel_tool_replay_and_final_text_signature() -> anyhow::Result<()> {
    let client = rig_vertexai::Client::from_env()?;
    let model = client.completion_model("gemini-4-hydrogen");
    let tools = vec![ToolDefinition {
        name: "lookup".into(),
        description: "Look up one key.".into(),
        parameters: json!({"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}),
    }];
    let mut history = vec![Message::user(
        "Call lookup twice in parallel, once for red and once for blue. Add the values.",
    )];
    anyhow::ensure!(
        model
            .count_tokens(&request(history.clone(), tools.clone(), "LOW")?)
            .await?
            > 0
    );
    let mut stream = model
        .stream(request(history.clone(), tools.clone(), "LOW")?)
        .await?;
    while let Some(item) = stream.next().await {
        item?;
    }
    let calls: Vec<_> = stream
        .choice
        .iter()
        .filter_map(|item| match item {
            AssistantContent::ToolCall(call) => Some(call.clone()),
            _ => None,
        })
        .collect();
    let [first, second] = calls.as_slice() else {
        anyhow::bail!("expected two calls")
    };
    anyhow::ensure!(first.id != second.id, "expected distinct parallel call IDs");
    anyhow::ensure!(
        first.signature.is_some() && second.signature.is_none(),
        "unexpected parallel signatures"
    );
    history.push(Message::Assistant {
        id: None,
        content: stream.choice,
    });
    for call in calls {
        let id = call
            .call_id
            .ok_or_else(|| anyhow::anyhow!("missing Gemini call ID"))?;
        history.push(Message::tool_result_with_call_id(call.id, Some(id), "3"));
    }
    let mut answer = model
        .stream(request(history.clone(), tools.clone(), "LOW")?)
        .await?;
    while let Some(item) = answer.next().await {
        item?;
    }
    let usage = answer
        .response
        .as_ref()
        .and_then(GetTokenUsage::token_usage)
        .ok_or_else(|| anyhow::anyhow!("missing terminal usage"))?;
    anyhow::ensure!(usage.input_tokens + usage.output_tokens == usage.total_tokens);
    anyhow::ensure!(answer.choice.iter().any(|c| matches!(c, AssistantContent::Reasoning(r) if r.content.iter().any(|p| matches!(p, rig_core::message::ReasoningContent::PartSignature { target: rig_core::message::SignedPart::Text {..}, ..})))), "final text signature missing");
    history.push(Message::Assistant {
        id: None,
        content: answer.choice,
    });
    history.push(Message::user("Repeat the sum in one digit."));
    let last = model.completion(request(history, tools, "XHIGH")?).await?;
    anyhow::ensure!(
        last.choice
            .iter()
            .any(|c| matches!(c, AssistantContent::Text(t) if t.text.contains('6'))),
        "answer did not retain both tool results"
    );
    Ok(())
}
