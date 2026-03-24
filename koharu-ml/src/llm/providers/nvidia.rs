use std::future::Future;
use std::pin::Pin;

use serde::Serialize;

use koharu_http::http::http_client;

use crate::llm::{Language, prompt::system_prompt};

use super::{AnyProvider, ensure_provider_success};

pub struct NvidiaProvider {
    pub api_key: String,
}

#[derive(Serialize)]
struct ChatMessage {
    role: &'static str,
    content: String,
}

#[derive(Serialize)]
struct ChatTemplateKwargs {
    enable_thinking: bool,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage>,
    max_tokens: u32,
    temperature: f32,
    top_p: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
}

impl AnyProvider for NvidiaProvider {
    fn translate<'a>(
        &'a self,
        source: &'a str,
        target_language: Language,
        model: &'a str,
    ) -> Pin<Box<dyn Future<Output = anyhow::Result<String>> + Send + 'a>> {
        Box::pin(async move {
            let (max_tokens, temperature, top_p, chat_template_kwargs) = match model {
                "mistralai/ministral-14b-instruct-2512" => (2048, 0.15, 1.0, None),
                "qwen/qwen3.5-122b-a10b" => (
                    16_384,
                    0.60,
                    0.95,
                    Some(ChatTemplateKwargs {
                        enable_thinking: true,
                    }),
                ),
                _ => (2048, 0.5, 1.0, None),
            };

            let body = ChatRequest {
                model,
                messages: vec![
                    ChatMessage {
                        role: "system",
                        content: system_prompt(target_language),
                    },
                    ChatMessage {
                        role: "user",
                        content: source.to_string(),
                    },
                ],
                max_tokens,
                temperature,
                top_p,
                chat_template_kwargs,
            };

            let response = http_client()
                .post("https://integrate.api.nvidia.com/v1/chat/completions")
                .bearer_auth(&self.api_key)
                .header("content-type", "application/json")
                .body(serde_json::to_vec(&body)?)
                .send()
                .await?;

            let resp: serde_json::Value = ensure_provider_success("nvidia", response)
                .await?
                .json()
                .await?;

            let text = resp["choices"][0]["message"]["content"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("NVIDIA returned no content"))?
                .to_string();

            Ok(text)
        })
    }
}
