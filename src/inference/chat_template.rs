//! Chat template system for formatting multi-turn conversations
//!
//! Supports auto-detection from GGUF metadata and common model families:
//! - ChatML (Qwen, Yi, OpenHermes, etc.)
//! - Llama 2 (Meta Llama 2 chat)
//! - Llama 3 (Meta Llama 3/3.1 Instruct)
//! - Mistral/Mixtral ([INST] format)
//! - Gemma (Google Gemma Instruct)
//! - Phi-3 (<|user|> format)
//! - GLM-4 ([gMASK]<sop><|user|> format)
//! - Muse Glimmer (<|start|>role<|message|> format)
//! - Zephyr (same as ChatML with system handled separately)
//! - Raw (no template, just concatenate content)

use crate::api::openai::{ChatMessage, Role};

/// Known chat template formats
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ChatTemplateFormat {
    /// `<|im_start|>role\ncontent<|im_end|>`
    ChatML,
    /// `[INST] <<SYS>>\nsystem\n<</SYS>>\n\nuser [/INST] assistant`
    Llama2,
    /// `<|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>`
    Llama3,
    /// `[INST] user [/INST] assistant</s>`
    Mistral,
    /// `<start_of_turn>role\ncontent<end_of_turn>`
    Gemma,
    /// Gemma 4: `<|turn>role\ncontent<turn|>`, with a system turn
    Gemma4,
    /// `<|user|>\ncontent<|end|>\n<|assistant|>\n`
    Phi3,
    /// GLM-4: `[gMASK]<sop><|user|>\ncontent<|assistant|>\n`, no end tags
    Glm4,
    /// GLM-4.7: `[gMASK]<sop><|user|>content<|assistant|>`, with the thinking
    /// left out of earlier replies (`<|assistant|></think>content`)
    Glm47,
    /// DeepSeek-V2: `User: content\n\nAssistant:`, replies end with
    /// `<｜end▁of▁sentence｜>`
    DeepSeek2,
    /// DeepSeek-V2.5 and later: `<｜User｜>content<｜Assistant｜>`
    DeepSeek3,
    /// Muse Glimmer: `<|start|>role<|message|>content<|eot|>`, always with a
    /// system turn; replies are addressed (`<|start|>assistant to=user`)
    MuseGlimmer,
    /// No template — just concatenate message content
    Raw,
}

impl ChatTemplateFormat {
    /// Try to detect template format from GGUF metadata chat_template string
    pub fn from_gguf_template(template: &str) -> Self {
        let t = template.to_lowercase();
        if t.contains("<|start|>system<|message|>") {
            ChatTemplateFormat::MuseGlimmer
        } else if t.contains("<|im_start|>") {
            ChatTemplateFormat::ChatML
        } else if t.contains("<|start_header_id|>") {
            ChatTemplateFormat::Llama3
        } else if t.contains("<<sys>>") {
            ChatTemplateFormat::Llama2
        } else if t.contains("[inst]") {
            ChatTemplateFormat::Mistral
        } else if t.contains("<|turn>") {
            ChatTemplateFormat::Gemma4
        } else if t.contains("<start_of_turn>") {
            ChatTemplateFormat::Gemma
        } else if t.contains("[gmask]<sop>") {
            ChatTemplateFormat::Glm4
        } else if t.contains("<|user|>") {
            ChatTemplateFormat::Phi3
        } else {
            ChatTemplateFormat::ChatML // default fallback
        }
    }

    /// Try to detect from model name/path
    pub fn from_model_name(name: &str) -> Self {
        let n = name.to_lowercase();
        if n.contains("llama-3") || n.contains("llama3") {
            ChatTemplateFormat::Llama3
        } else if n.contains("llama-2") || n.contains("llama2") {
            ChatTemplateFormat::Llama2
        } else if n.contains("mistral") || n.contains("mixtral") {
            ChatTemplateFormat::Mistral
        } else if n.contains("gemma") {
            ChatTemplateFormat::Gemma
        } else if n.contains("phi-3") || n.contains("phi3") {
            ChatTemplateFormat::Phi3
        } else {
            // ChatML is a safe default (also used by Qwen, Yi, OpenHermes)
            ChatTemplateFormat::ChatML
        }
    }

    /// Get the stop sequences for this template format
    pub fn stop_sequences(&self) -> Vec<String> {
        match self {
            ChatTemplateFormat::ChatML => vec!["<|im_end|>".to_string()],
            ChatTemplateFormat::Llama2 => vec!["</s>".to_string()],
            ChatTemplateFormat::Llama3 => vec!["<|eot_id|>".to_string()],
            ChatTemplateFormat::Mistral => vec!["</s>".to_string()],
            ChatTemplateFormat::Gemma => vec!["<end_of_turn>".to_string()],
            ChatTemplateFormat::Gemma4 => vec!["<turn|>".to_string()],
            ChatTemplateFormat::Phi3 => vec!["<|end|>".to_string()],
            ChatTemplateFormat::Glm4 | ChatTemplateFormat::Glm47 => {
                vec!["<|user|>".to_string(), "<|observation|>".to_string()]
            }
            ChatTemplateFormat::DeepSeek2 | ChatTemplateFormat::DeepSeek3 => {
                vec!["<｜end▁of▁sentence｜>".to_string()]
            }
            ChatTemplateFormat::MuseGlimmer => vec!["<|eot|>".to_string()],
            ChatTemplateFormat::Raw => vec![],
        }
    }
}

/// Format chat messages using the specified template
pub fn format_chat(messages: &[ChatMessage], format: ChatTemplateFormat) -> String {
    match format {
        ChatTemplateFormat::ChatML => format_chatml(messages),
        ChatTemplateFormat::Llama2 => format_llama2(messages),
        ChatTemplateFormat::Llama3 => format_llama3(messages),
        ChatTemplateFormat::Mistral => format_mistral(messages),
        ChatTemplateFormat::Gemma => format_gemma(messages),
        ChatTemplateFormat::Gemma4 => format_gemma4(messages),
        ChatTemplateFormat::Phi3 => format_phi3(messages),
        ChatTemplateFormat::Glm4 => format_glm4(messages),
        ChatTemplateFormat::Glm47 => format_glm47(messages),
        ChatTemplateFormat::DeepSeek2 => format_deepseek2(messages),
        ChatTemplateFormat::DeepSeek3 => format_deepseek3(messages),
        ChatTemplateFormat::MuseGlimmer => format_muse_glimmer(messages),
        ChatTemplateFormat::Raw => format_raw(messages),
    }
}

fn format_chatml(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        prompt.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            msg.role.as_str(),
            msg.content
        ));
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

fn format_llama2(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    let system_msg = messages
        .iter()
        .find(|m| m.role == Role::System)
        .map(|m| m.content.as_str());

    let non_system: Vec<&ChatMessage> =
        messages.iter().filter(|m| m.role != Role::System).collect();

    for (i, msg) in non_system.iter().enumerate() {
        match msg.role {
            Role::User => {
                prompt.push_str("<s>[INST] ");
                if i == 0 {
                    if let Some(sys) = system_msg {
                        prompt.push_str(&format!("<<SYS>>\n{}\n<</SYS>>\n\n", sys));
                    }
                }
                prompt.push_str(&format!("{} [/INST]", msg.content));
            }
            Role::Assistant => {
                prompt.push_str(&format!(" {}</s>", msg.content));
            }
            _ => {}
        }
    }
    prompt
}

fn format_llama3(messages: &[ChatMessage]) -> String {
    let mut prompt = String::from("<|begin_of_text|>");
    for msg in messages {
        prompt.push_str(&format!(
            "<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
            msg.role.as_str(),
            msg.content
        ));
    }
    prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    prompt
}

fn format_mistral(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    let mut user_content = String::new();

    for msg in messages {
        match msg.role {
            Role::System => {
                // Mistral has no system token; prepend to first user message
                user_content.push_str(&msg.content);
                user_content.push_str("\n\n");
            }
            Role::User => {
                user_content.push_str(&msg.content);
                prompt.push_str(&format!("[INST] {} [/INST]", user_content));
                user_content.clear();
            }
            Role::Assistant => {
                prompt.push_str(&format!(" {}</s> ", msg.content));
            }
            Role::Tool => {
                prompt.push_str(&format!("[INST] Tool result: {} [/INST]", msg.content));
            }
        }
    }
    prompt
}

fn format_gemma(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        let role = match msg.role {
            Role::System | Role::User | Role::Tool => "user",
            Role::Assistant => "model",
        };
        prompt.push_str(&format!(
            "<start_of_turn>{}\n{}<end_of_turn>\n",
            role, msg.content
        ));
    }
    prompt.push_str("<start_of_turn>model\n");
    prompt
}

/// Gemma 4's template without tools or thinking: each message trimmed, in
/// a turn named `system`, `user` or `model`; tool results go in user turns.
fn format_gemma4(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        let role = match msg.role {
            Role::System => "system",
            Role::User | Role::Tool => "user",
            Role::Assistant => "model",
        };
        prompt.push_str(&format!("<|turn>{role}\n{}<turn|>\n", msg.content.trim()));
    }
    prompt.push_str("<|turn>model\n");
    prompt
}

fn format_phi3(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        let role = match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        prompt.push_str(&format!("<|{}|>\n{}<|end|>\n", role, msg.content));
    }
    prompt.push_str("<|assistant|>\n");
    prompt
}

/// GLM-4's template without tools (llama.cpp's `chatglm4`): `[gMASK]<sop>`,
/// then each message after its role tag; the reply follows `<|assistant|>`.
/// Tool results go in `observation` turns.
fn format_glm4(messages: &[ChatMessage]) -> String {
    let mut prompt = String::from("[gMASK]<sop>");
    for msg in messages {
        let role = match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "observation",
        };
        prompt.push_str(&format!("<|{role}|>\n{}", msg.content));
    }
    prompt.push_str("<|assistant|>\n");
    prompt
}

/// A reply without its thinking, for the conversation history.
pub fn without_thinking(reply: &str) -> &str {
    reply.rsplit("</think>").next().unwrap_or(reply).trim()
}

/// GLM-4.7's template without tools, with thinking on (its default).
fn format_glm47(messages: &[ChatMessage]) -> String {
    let mut prompt = String::from("[gMASK]<sop>");
    for msg in messages {
        let text = &msg.content;
        prompt.push_str(&match msg.role {
            Role::System => format!("<|system|>{text}"),
            Role::User => format!("<|user|>{text}"),
            Role::Assistant => format!("<|assistant|></think>{}", without_thinking(text)),
            Role::Tool => format!("<|observation|><tool_response>{text}</tool_response>"),
        });
    }
    prompt.push_str("<|assistant|><think>");
    prompt
}

/// DeepSeek-V2's template (llama.cpp's `deepseek2`).
fn format_deepseek2(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        let text = &msg.content;
        prompt.push_str(&match msg.role {
            Role::System => format!("{text}\n\n"),
            Role::User | Role::Tool => format!("User: {text}\n\n"),
            Role::Assistant => format!("Assistant: {text}<｜end▁of▁sentence｜>"),
        });
    }
    prompt.push_str("Assistant:");
    prompt
}

/// DeepSeek-V2.5's template (llama.cpp's `deepseek3`).
fn format_deepseek3(messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    for msg in messages {
        let text = &msg.content;
        prompt.push_str(&match msg.role {
            Role::System => format!("{text}\n\n"),
            Role::User | Role::Tool => format!("<｜User｜>{text}"),
            Role::Assistant => format!("<｜Assistant｜>{text}<｜end▁of▁sentence｜>"),
        });
    }
    prompt.push_str("<｜Assistant｜>");
    prompt
}

/// Muse Glimmer's template without tools, at its default reasoning
/// strength: the system turn (see [`muse_glimmer_system`]) with the first
/// system message in it, then the turns, then `<|start|>assistant`. Earlier
/// replies keep only their answer (see [`muse_glimmer_answer`]).
fn format_muse_glimmer(messages: &[ChatMessage]) -> String {
    let (instructions, rest) = match messages.first() {
        Some(m) if m.role == Role::System => (Some(m.content.as_str()), &messages[1..]),
        _ => (None, messages),
    };
    let mut prompt = muse_glimmer_turn("system", &muse_glimmer_system(instructions));
    for msg in rest {
        let role = match msg.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        };
        prompt.push_str(&muse_glimmer_turn(role, &msg.content));
    }
    prompt.push_str("<|start|>assistant");
    prompt
}

/// One Muse Glimmer turn; an assistant's is its answer, addressed to the
/// user.
pub fn muse_glimmer_turn(role: &str, text: &str) -> String {
    match role {
        "assistant" => format!(
            "<|start|>assistant to=user<|message|>{}<|eot|>",
            muse_glimmer_answer(text)
        ),
        _ => format!("<|start|>{role}<|message|>{text}<|eot|>"),
    }
}

/// The reasoning strength the template uses by default (`xhigh`).
const MUSE_GLIMMER_REASONING: u32 = 512;
/// The knowledge cutoff the template states by default.
const MUSE_GLIMMER_CUTOFF: &str = "2026-02-28";

/// The text of Muse Glimmer's system turn, as its template writes it
/// without tools: who the model is, its knowledge cutoff, today's date,
/// the caller's `instructions`, the reasoning strength (unless the
/// instructions set one) and the recipients its messages may have.
pub fn muse_glimmer_system(instructions: Option<&str>) -> String {
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs"
            .to_string(),
        format!("Knowledge cutoff: {MUSE_GLIMMER_CUTOFF}."),
        format!("Current date: {}.", today()),
    ];
    let instructions = instructions.map(|i| {
        i.replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH")
    });
    let sets_strength = instructions
        .as_deref()
        .is_some_and(|i| i.to_lowercase().contains("reasoning strength:"));
    parts.extend(instructions.filter(|i| !i.is_empty()));
    if !sets_strength {
        parts.push(format!("Reasoning strength: {MUSE_GLIMMER_REASONING}."));
    }
    parts.push(
        "Use the appropriate recipient for each message:\n\n\
         - \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
         - \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\
         \n# Valid recipients: \"self\", \"commentary\", \"user\"."
            .to_string(),
    );
    parts.join("\n\n")
}

/// The answer in a Muse Glimmer reply: the last message addressed to the
/// user, without its header and end token; the whole reply if it has none.
pub fn muse_glimmer_answer(reply: &str) -> &str {
    const TO_USER: &str = "to=user<|message|>";
    let answer = match reply.rfind(TO_USER) {
        Some(at) => &reply[at + TO_USER.len()..],
        None => reply,
    };
    answer
        .trim_end_matches("<|eot|>")
        .trim_end_matches("<|eom|>")
        .trim()
}

/// Today's date (UTC) as `YYYY-MM-DD`.
fn today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let (y, m, d) = civil_from_days((secs / 86_400) as i64);
    format!("{y:04}-{m:02}-{d:02}")
}

/// The calendar date `days` after 1970-01-01 (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

fn format_raw(messages: &[ChatMessage]) -> String {
    messages
        .iter()
        .map(|m| m.content.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_messages() -> Vec<ChatMessage> {
        vec![
            ChatMessage {
                role: Role::System,
                content: "You are helpful.".to_string(),
            },
            ChatMessage {
                role: Role::User,
                content: "Hello".to_string(),
            },
        ]
    }

    #[test]
    fn test_chatml_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::ChatML);
        assert!(result.contains("<|im_start|>system\nYou are helpful.<|im_end|>"));
        assert!(result.contains("<|im_start|>user\nHello<|im_end|>"));
        assert!(result.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_llama3_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::Llama3);
        assert!(result.starts_with("<|begin_of_text|>"));
        assert!(result.contains("<|start_header_id|>system<|end_header_id|>"));
        assert!(result.contains("<|start_header_id|>user<|end_header_id|>"));
        assert!(result.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
    }

    #[test]
    fn test_llama2_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::Llama2);
        assert!(result.contains("<<SYS>>"));
        assert!(result.contains("You are helpful."));
        assert!(result.contains("[INST]"));
        assert!(result.contains("[/INST]"));
    }

    #[test]
    fn test_mistral_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::Mistral);
        assert!(result.contains("[INST]"));
        assert!(result.contains("You are helpful."));
        assert!(result.contains("Hello"));
    }

    #[test]
    fn test_gemma_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::Gemma4);
        assert!(result.starts_with("<|turn>system\n"), "{result}");
        assert!(result.contains("<turn|>\n<|turn>user\n"), "{result}");
        assert!(result.ends_with("<turn|>\n<|turn>model\n"), "{result}");

        let result = format_chat(&msgs, ChatTemplateFormat::Gemma);
        assert!(result.contains("<start_of_turn>user"));
        assert!(result.contains("<end_of_turn>"));
        assert!(result.ends_with("<start_of_turn>model\n"));
    }

    #[test]
    fn test_phi3_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::Phi3);
        assert!(result.contains("<|system|>"));
        assert!(result.contains("<|user|>"));
        assert!(result.contains("<|end|>"));
        assert!(result.ends_with("<|assistant|>\n"));
    }

    #[test]
    fn test_glm47_and_deepseek_formats() {
        let mut msgs = make_messages();
        msgs.truncate(2);
        assert_eq!(
            format_chat(&msgs, ChatTemplateFormat::Glm47),
            "[gMASK]<sop><|system|>You are helpful.<|user|>Hello<|assistant|><think>"
        );
        assert_eq!(
            format_chat(&msgs, ChatTemplateFormat::DeepSeek2),
            "You are helpful.\n\nUser: Hello\n\nAssistant:"
        );
        assert_eq!(
            format_chat(&msgs, ChatTemplateFormat::DeepSeek3),
            "You are helpful.\n\n<｜User｜>Hello<｜Assistant｜>"
        );
        assert_eq!(without_thinking("<think>a</think>\n\nb "), "b");
        assert_eq!(without_thinking("plain"), "plain");
    }

    #[test]
    fn test_glm4_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::Glm4);
        assert_eq!(
            result,
            "[gMASK]<sop><|system|>\nYou are helpful.<|user|>\nHello<|assistant|>\n"
        );
        assert_eq!(
            ChatTemplateFormat::from_gguf_template("[gMASK]<sop>{% for m in messages %}<|user|>"),
            ChatTemplateFormat::Glm4
        );
    }

    #[test]
    fn test_detect_from_gguf_template() {
        assert_eq!(
            ChatTemplateFormat::from_gguf_template("{% for m in messages %}<|im_start|>"),
            ChatTemplateFormat::ChatML
        );
        assert_eq!(
            ChatTemplateFormat::from_gguf_template("<|start_header_id|>{{role}}"),
            ChatTemplateFormat::Llama3
        );
        assert_eq!(
            ChatTemplateFormat::from_gguf_template("<<SYS>>system<</SYS>>"),
            ChatTemplateFormat::Llama2
        );
        assert_eq!(
            ChatTemplateFormat::from_gguf_template("[INST] {{user}} [/INST]"),
            ChatTemplateFormat::Mistral
        );
    }

    #[test]
    fn test_detect_from_model_name() {
        assert_eq!(
            ChatTemplateFormat::from_model_name("Meta-Llama-3.1-8B-Instruct"),
            ChatTemplateFormat::Llama3
        );
        assert_eq!(
            ChatTemplateFormat::from_model_name("Mistral-7B-Instruct-v0.3"),
            ChatTemplateFormat::Mistral
        );
        assert_eq!(
            ChatTemplateFormat::from_model_name("gemma-2-9b-it"),
            ChatTemplateFormat::Gemma
        );
    }

    #[test]
    fn test_stop_sequences() {
        assert_eq!(
            ChatTemplateFormat::ChatML.stop_sequences(),
            vec!["<|im_end|>"]
        );
        assert_eq!(
            ChatTemplateFormat::Llama3.stop_sequences(),
            vec!["<|eot_id|>"]
        );
        assert!(ChatTemplateFormat::Raw.stop_sequences().is_empty());
    }

    #[test]
    fn test_raw_format() {
        let msgs = make_messages();
        let result = format_chat(&msgs, ChatTemplateFormat::Raw);
        assert_eq!(result, "You are helpful.\nHello");
    }

    #[test]
    fn test_multi_turn_chatml() {
        let msgs = vec![
            ChatMessage {
                role: Role::System,
                content: "You are helpful.".to_string(),
            },
            ChatMessage {
                role: Role::User,
                content: "Hi".to_string(),
            },
            ChatMessage {
                role: Role::Assistant,
                content: "Hello!".to_string(),
            },
            ChatMessage {
                role: Role::User,
                content: "How are you?".to_string(),
            },
        ];
        let result = format_chat(&msgs, ChatTemplateFormat::ChatML);
        assert!(result.contains("<|im_start|>assistant\nHello!<|im_end|>"));
        assert!(result.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn test_multi_turn_llama2() {
        let msgs = vec![
            ChatMessage {
                role: Role::User,
                content: "Hi".to_string(),
            },
            ChatMessage {
                role: Role::Assistant,
                content: "Hello!".to_string(),
            },
            ChatMessage {
                role: Role::User,
                content: "Bye".to_string(),
            },
        ];
        let result = format_chat(&msgs, ChatTemplateFormat::Llama2);
        assert!(result.contains("[INST] Hi [/INST]"));
        assert!(result.contains(" Hello!</s>"));
        assert!(result.contains("[INST] Bye [/INST]"));
    }

    /// Muse Glimmer: the system turn always comes first, with the first
    /// system message inside it, and earlier replies keep only their answer.
    #[test]
    fn test_muse_glimmer_format() {
        let m = |role, text: &str| ChatMessage {
            role,
            content: text.to_string(),
        };
        let reply = " to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>Hi!";
        let p = format_chat(
            &[
                m(Role::System, "Be brief. Reasoning effort: 8"),
                m(Role::User, "Hello"),
                m(Role::Assistant, reply),
                m(Role::User, "Bye"),
            ],
            ChatTemplateFormat::MuseGlimmer,
        );
        let system = muse_glimmer_system(Some("Be brief. Reasoning effort: 8"));
        assert!(system.starts_with("You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: "));
        assert!(
            system.contains("\n\nBe brief. Reasoning strength: 8\n\nUse the appropriate recipient")
        );
        assert!(!system.contains("Reasoning strength: 512."));
        assert!(system.ends_with("# Valid recipients: \"self\", \"commentary\", \"user\"."));
        assert!(muse_glimmer_system(None).contains("\n\nReasoning strength: 512.\n\n"));
        assert_eq!(
            p,
            format!(
                "<|start|>system<|message|>{system}<|eot|><|start|>user<|message|>Hello<|eot|>\
                 <|start|>assistant to=user<|message|>Hi!<|eot|><|start|>user<|message|>Bye<|eot|>\
                 <|start|>assistant"
            )
        );
        assert_eq!(muse_glimmer_answer("plain"), "plain");
        assert_eq!(
            ChatTemplateFormat::from_gguf_template("{{- '<|start|>system<|message|>' -}}"),
            ChatTemplateFormat::MuseGlimmer
        );
    }

    #[test]
    fn test_civil_from_days() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
        assert_eq!(civil_from_days(20_807), (2026, 12, 20));
    }
}
