//! Muse Glimmer 1.5 chat format (a faithful port of the official
//! chat_template.jinja for text chats without tools) and a streaming parser
//! for the model's multi-channel output (`to=self` reasoning, `to=commentary`,
//! `to=user`).

use crate::tokenizer::Tokenizer;

#[derive(Clone, Debug, Default)]
pub struct Message {
    pub role: String, // system | user | assistant
    pub content: String,
    /// an earlier assistant turn's reasoning, if the client sends it back
    pub reasoning: String,
}

pub struct ChatOptions {
    pub reasoning_effort: String, // low | medium | high | xhigh
    pub current_date: Option<String>,
    pub cutoff_date: String,
    /// false: skip the reasoning channel and answer directly ("thinking off")
    pub think: bool,
}

impl Default for ChatOptions {
    fn default() -> Self {
        ChatOptions { reasoning_effort: "high".into(), current_date: None, cutoff_date: "2026-02-28".into(), think: true }
    }
}

pub struct Specials {
    pub bos: String,
    pub start: String,
    pub message: String,
    pub eot: String,
    pub eom: String,
}

impl Specials {
    pub fn from_tokenizer(t: &Tokenizer) -> Specials {
        let s = |n: &str| t.special_named(n).and_then(|id| t.special_text(id)).unwrap_or("").to_string();
        Specials { bos: s("begin_of_text"), start: s("start"), message: s("message"), eot: s("eot"), eom: s("eom") }
    }
}

fn esc(s: &str) -> String {
    s.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
}

const RECIPIENTS: &str = "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".";

pub fn effort_value(e: &str) -> u32 {
    match e {
        "low" => 8,
        "medium" => 32,
        "high" => 256,
        _ => 512,
    }
}

/// Render the prompt text ending with the generation prompt `<​|start|>assistant`.
pub fn render(sp: &Specials, msgs: &[Message], opt: &ChatOptions) -> String {
    render_parts(sp, msgs, opt).into_iter().map(|p| p.1).collect()
}

/// The prompt as pieces, each starting at a special token so they can be
/// tokenized separately: (index into `msgs` for message pieces, text).
pub fn render_parts(sp: &Specials, msgs: &[Message], opt: &ChatOptions) -> Vec<(Option<usize>, String)> {
    let mut out = Vec::new();
    let mut rest_from = 0;
    let mut instructions: Option<String> = None;
    if let Some(m) = msgs.first() {
        if m.role == "system" || m.role == "developer" {
            instructions = Some(
                esc(&m.content)
                    .replace("Reasoning effort", "Reasoning strength")
                    .replace("Reasoning Effort", "Reasoning Strength")
                    .replace("reasoning effort", "reasoning strength")
                    .replace("REASONING EFFORT", "REASONING STRENGTH"),
            );
            rest_from = 1;
        }
    }
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        format!("Knowledge cutoff: {}.", opt.cutoff_date),
    ];
    if let Some(d) = &opt.current_date {
        parts.push(format!("Current date: {d}."));
    }
    if let Some(i) = &instructions {
        if !i.is_empty() {
            parts.push(i.clone());
        }
    }
    let lower = instructions.clone().unwrap_or_default().to_lowercase();
    if !lower.contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {}.", effort_value(&opt.reasoning_effort)));
    }
    parts.push(RECIPIENTS.to_string());
    out.push((None, format!("{}{}system{}{}{}", sp.bos, sp.start, sp.message, parts.join("\n\n"), sp.eot)));
    for (i, m) in msgs.iter().enumerate().skip(rest_from) {
        let text = match m.role.as_str() {
            "system" | "developer" => format!("{}{}{}{}{}", sp.start, m.role, sp.message, esc(&m.content), sp.eot),
            "user" => format!("{}user{}{}{}", sp.start, sp.message, esc(&m.content), sp.eot),
            "assistant" => {
                let mut t = String::new();
                if !m.reasoning.is_empty() {
                    t.push_str(&format!("{}assistant to=self{}{}{}", sp.start, sp.message, esc(&m.reasoning), sp.eom));
                }
                if !m.content.is_empty() || m.reasoning.is_empty() {
                    t.push_str(&format!("{}assistant to=user{}{}{}", sp.start, sp.message, esc(&m.content), sp.eot));
                }
                t
            }
            _ => continue,
        };
        out.push((Some(i), text));
    }
    let mut gp = format!("{}assistant", sp.start);
    if !opt.think {
        // answer directly in the user channel, skipping the reasoning message
        gp.push_str(&format!(" to=user{}", sp.message));
    }
    out.push((None, gp));
    out
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// text for a channel: "self" (reasoning), "commentary" or "user"
    Text { channel: String, text: String },
    ChannelStart(String),
    End,
}

/// Streaming parser: feed decoded token text + whether the token was special.
pub struct OutputParser {
    in_header: bool,
    header: String,
    channel: String,
    start_tok: String,
    message_tok: String,
    eot_tok: String,
    eom_tok: String,
}

impl OutputParser {
    pub fn new(sp: &Specials) -> OutputParser {
        // generation begins right after "<|start|>assistant", i.e. inside a header
        OutputParser {
            in_header: true,
            header: String::new(),
            channel: String::new(),
            start_tok: sp.start.clone(),
            message_tok: sp.message.clone(),
            eot_tok: sp.eot.clone(),
            eom_tok: sp.eom.clone(),
        }
    }
    /// Start already inside a channel (the prompt pre-filled its header).
    pub fn start_in(&mut self, channel: &str) {
        self.in_header = false;
        self.header.clear();
        self.channel = channel.to_string();
    }
    pub fn feed(&mut self, text: &str, special: bool) -> Vec<Event> {
        let mut ev = Vec::new();
        if special {
            if text == self.message_tok {
                let h = self.header.trim();
                let ch = h.split("to=").nth(1).map(|s| s.trim().to_string()).unwrap_or_else(|| "user".into());
                self.channel = ch.clone();
                self.in_header = false;
                self.header.clear();
                ev.push(Event::ChannelStart(ch));
            } else if text == self.start_tok {
                self.in_header = true;
                self.header.clear();
            } else if text == self.eot_tok {
                ev.push(Event::End);
            } else if text == self.eom_tok {
                self.in_header = true; // next message header follows (after <|start|>)
                self.header.clear();
            }
            return ev;
        }
        if self.in_header {
            self.header.push_str(text);
        } else if !text.is_empty() {
            ev.push(Event::Text { channel: self.channel.clone(), text: text.to_string() });
        }
        ev
    }
}
