//! Incremental Gemma output decoder. Control tokens can span arbitrary UTF-8 deltas.
use serde_json::Value;

use super::prompt::QUOTE;

const THOUGHT: &str = "<|channel>thought\n";
const END: &str = "<channel|>";
const CALL: &str = "<|tool_call>";
const CLOSE: &str = "<tool_call|>";

#[derive(Debug, PartialEq)]
pub(super) enum Delta {
    Text(String),
    Thinking(String),
    Call(String, Value),
}

#[derive(Default)]
enum Mode {
    #[default]
    Text,
    Thinking,
    Call,
}

#[derive(Default)]
pub(super) struct Decoder {
    pending: String,
    mode: Mode,
}

impl Decoder {
    pub(super) fn push(&mut self, piece: &str, end: bool) -> Vec<Delta> {
        self.pending.push_str(piece);
        let mut out = Vec::new();
        while !self.pending.is_empty() {
            let markers: &[&str] = match self.mode {
                Mode::Text => &[THOUGHT, CALL],
                Mode::Thinking => &[END],
                Mode::Call => {
                    // A tool can be large. Search only the new bytes and the overlap
                    // where a split closing delimiter could start.
                    let start = self
                        .pending
                        .len()
                        .saturating_sub(piece.len().saturating_add(CLOSE.len() - 1));
                    let start = self.pending.floor_char_boundary(start);
                    let Some(offset) = self.pending[start..].find(CLOSE) else {
                        break;
                    };
                    let (body, tail) = self.pending.split_at(start + offset);
                    let rest = &tail[CLOSE.len()..];
                    if let Some(call) = parse_call(body) {
                        out.push(call);
                    } else {
                        out.push(Delta::Text(format!("{CALL}{body}{CLOSE}")));
                    }
                    self.pending = rest.to_owned();
                    self.mode = Mode::Text;
                    continue;
                }
            };
            let found = markers
                .iter()
                .filter_map(|&m| self.pending.find(m).map(|i| (i, m)))
                .min();
            let visible = found.map_or_else(
                || {
                    if end {
                        return self.pending.len();
                    }
                    self.pending
                        .char_indices()
                        .rev()
                        .take(THOUGHT.len())
                        .filter(|(i, _)| markers.iter().any(|m| m.starts_with(&self.pending[*i..])))
                        .map(|(i, _)| i)
                        .min()
                        .unwrap_or(self.pending.len())
                },
                |(i, _)| i,
            );
            if visible > 0 {
                let text = self.pending.drain(..visible).collect();
                out.push(if matches!(self.mode, Mode::Thinking) {
                    Delta::Thinking(text)
                } else {
                    Delta::Text(text)
                });
            }
            let Some((_, marker)) = found else {
                break;
            };
            self.pending.drain(..marker.len());
            self.mode = match marker {
                THOUGHT => Mode::Thinking,
                CALL => Mode::Call,
                _ => Mode::Text,
            };
        }
        out
    }
}

fn parse_call(body: &str) -> Option<Delta> {
    let (name, args) = body.trim().strip_prefix("call:")?.split_once('{')?;
    let name = super::prompt::name(&Value::String(name.trim().into()))
        .ok()?
        .to_owned();
    let args = format!("{{{args}");
    let value: Value = serde_json::from_str(&args)
        .ok()
        .or_else(|| native_json(&args))?;
    value.is_object().then_some(Delta::Call(name, value))
}

// Quote bare object keys and escape Gemma strings before handing nesting and numbers to serde.
fn native_json(mut input: &str) -> Option<Value> {
    let mut json = String::new();
    while !input.is_empty() {
        if let Some(rest) = input.strip_prefix(QUOTE) {
            let (text, tail) = rest.split_once(QUOTE)?;
            json.push_str(&serde_json::to_string(text).ok()?);
            input = tail;
        } else {
            let c = input.chars().next()?;
            if c.is_ascii_alphabetic() || c == '_' {
                let len = input
                    .bytes()
                    .take_while(|b| b.is_ascii_alphanumeric() || b"_.-".contains(b))
                    .count();
                let (word, rest) = input.split_at(len);
                if rest.trim_start().starts_with(':') {
                    json.push('"');
                    json.push_str(word);
                    json.push('"');
                } else {
                    json.push_str(word);
                }
                input = rest;
            } else {
                json.push(c);
                input = &input[c.len_utf8()..];
            }
        }
    }
    serde_json::from_str(&json).ok()
}
