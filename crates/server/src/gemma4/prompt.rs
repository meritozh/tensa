//! Translate API histories into Gemma's native tool and thought channels.
use std::collections::HashMap;

use gemma4_rs::{ChatContent, ChatMessage, ContentPart};
use serde_json::{Value, json};

use super::{Api, ApiError, Request, parse_part};

pub(super) const QUOTE: &str = r#"<|"|>"#;
const THINK: &str = "<|think|>";
const TOOL_OPEN: &str = "<|tool>";
const TOOL_CLOSE: &str = "<tool|>";
const CALL_OPEN: &str = "<|tool_call>";
const CALL_CLOSE: &str = "<tool_call|>";
const RESP_OPEN: &str = "<|tool_response>";
const RESP_CLOSE: &str = "<tool_response|>";
const CHANNEL_OPEN: &str = "<|channel>";
const CHANNEL_CLOSE: &str = "<channel|>";

pub(super) fn name(value: &Value) -> Result<&str, ApiError> {
    value
        .as_str()
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 128
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
        })
        .ok_or_else(|| ApiError::bad_request("invalid function name"))
}

fn push_text(parts: &mut Vec<ContentPart>, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(ContentPart::Text(last)) = parts.last_mut() {
        last.push_str(text);
    } else {
        parts.push(ContentPart::Text(text.to_owned()));
    }
}

fn push_control(parts: &mut Vec<ContentPart>, token: &str) {
    parts.push(ContentPart::Control(token.to_owned()));
}

fn push_native(parts: &mut Vec<ContentPart>, value: &Value) {
    match value {
        Value::String(s) => {
            push_control(parts, QUOTE);
            push_text(parts, s);
            push_control(parts, QUOTE);
        }
        Value::Object(obj) => {
            // Gemma's template uses dictsort even when serde_json preserves insertion order.
            push_text(parts, "{");
            let mut pairs = obj.iter().collect::<Vec<_>>();
            pairs.sort_unstable_by_key(|(key, _)| *key);
            for (i, (k, v)) in pairs.into_iter().enumerate() {
                if i > 0 {
                    push_text(parts, ",");
                }
                push_text(parts, k);
                push_text(parts, ":");
                push_native(parts, v);
            }
            push_text(parts, "}");
        }
        Value::Array(arr) => {
            push_text(parts, "[");
            for (i, v) in arr.iter().enumerate() {
                if i > 0 {
                    push_text(parts, ",");
                }
                push_native(parts, v);
            }
            push_text(parts, "]");
        }
        _ => push_text(parts, &value.to_string()),
    }
}

fn sanitize_type(value: &Value) -> (Option<Value>, bool) {
    match value {
        Value::String(kind) => (Some(Value::String(kind.to_ascii_uppercase())), false),
        Value::Array(items) => {
            let mut nullable = false;
            let mut types = Vec::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    if s.eq_ignore_ascii_case("null") {
                        nullable = true;
                    } else {
                        types.push(s.to_ascii_uppercase());
                    }
                }
            }
            let normalized = match types.as_slice() {
                [] => None,
                [single] => Some(Value::String(single.clone())),
                _ => Some(Value::Array(types.into_iter().map(Value::String).collect())),
            };
            (normalized, nullable)
        }
        _ => (None, false),
    }
}

// Mirror Gemma 4's official `format_parameters` template by keeping only the schema
// fields Gemma was trained on and stripping JSON-Schema metadata like `$schema`/`title`/`default`.
fn sanitize_schema_node(schema: &Value) -> Value {
    let Some(obj) = schema.as_object() else {
        return schema.clone();
    };
    let mut out = serde_json::Map::new();
    if let Some(desc) = obj
        .get("description")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        out.insert("description".into(), Value::String(desc.to_owned()));
    }
    let mut nullable = obj
        .get("nullable")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if let Some(raw_type) = obj.get("type") {
        let (kind, from_union) = sanitize_type(raw_type);
        nullable |= from_union;
        if let Some(kind) = kind {
            out.insert("type".into(), kind);
        }
    }
    if nullable {
        out.insert("nullable".into(), Value::Bool(true));
    }
    if let Some(variants) = obj
        .get("enum")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        out.insert("enum".into(), Value::Array(variants.clone()));
    }
    if let Some(items) = obj.get("items").filter(|v| v.is_object()) {
        out.insert("items".into(), sanitize_schema_node(items));
    }
    if let Some(props) = obj
        .get("properties")
        .and_then(Value::as_object)
        .filter(|p| !p.is_empty())
    {
        let clean_props = props
            .iter()
            .map(|(k, v)| (k.clone(), sanitize_schema_node(v)))
            .collect();
        out.insert("properties".into(), Value::Object(clean_props));
    }
    if let Some(required) = obj
        .get("required")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        out.insert("required".into(), Value::Array(required.clone()));
    }
    Value::Object(out)
}

fn sanitize_parameters(params: &Value) -> Value {
    let Some(obj) = params.as_object() else {
        return params.clone();
    };
    let mut out = serde_json::Map::new();
    if let Some(props) = obj
        .get("properties")
        .and_then(Value::as_object)
        .filter(|p| !p.is_empty())
    {
        let clean_props = props
            .iter()
            .map(|(k, v)| (k.clone(), sanitize_schema_node(v)))
            .collect();
        out.insert("properties".into(), Value::Object(clean_props));
    }
    if let Some(required) = obj
        .get("required")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
    {
        out.insert("required".into(), Value::Array(required.clone()));
    }
    if let Some(raw_type) = obj.get("type")
        && let (Some(kind), _) = sanitize_type(raw_type)
    {
        out.insert("type".into(), kind);
    }
    Value::Object(out)
}

fn append_declarations(req: &Request, parts: &mut Vec<ContentPart>) -> Result<(), ApiError> {
    let choice = &req.tool_choice;
    let mode = choice
        .as_str()
        .or_else(|| choice["type"].as_str())
        .unwrap_or("auto");
    let selected = match mode {
        "none" => return Ok(()),
        "auto" | "required" | "any" => None,
        "function" | "tool" => Some(name(
            choice
                .get("function")
                .unwrap_or(choice)
                .get("name")
                .unwrap_or(&Value::Null),
        )?),
        _ => return Err(ApiError::bad_request("invalid tool_choice")),
    };
    if req.tools.len() > 256 {
        return Err(ApiError::bad_request("too many tools"));
    }
    let mut emitted = 0usize;
    for tool in &req.tools {
        let f = tool.get("function").unwrap_or(tool);
        let n = name(&f["name"])?;
        if selected.is_some_and(|s| s != n) {
            continue;
        }
        let mut definition = json!({"description":f["description"].as_str().unwrap_or_default()});
        if let Some(params) = f.get("parameters").or_else(|| f.get("input_schema")) {
            if !params.is_object() {
                return Err(ApiError::bad_request("expected object schema"));
            }
            definition["parameters"] = sanitize_parameters(params);
        }
        push_control(parts, TOOL_OPEN);
        push_text(parts, &format!("declaration:{n}"));
        push_native(parts, &definition);
        push_control(parts, TOOL_CLOSE);
        emitted += 1;
    }
    if mode != "auto" && emitted == 0 {
        return Err(ApiError::bad_request(
            "tool_choice requires a matching function",
        ));
    }
    Ok(())
}

fn system_prompt(req: &Request) -> Result<(bool, String), ApiError> {
    let thinking = req.thinking["type"] == "enabled"
        || req.enable_thinking == Some(true)
        || req
            .reasoning_effort
            .as_deref()
            .or_else(|| req.reasoning["effort"].as_str())
            .is_some_and(|s| s != "none");
    let mut system = String::new();
    let format = req
        .response_format
        .as_ref()
        .or_else(|| req.text.get("format"))
        .or_else(|| req.output_config.get("format"));
    if let Some(value) = req.system.as_ref().or(req.instructions.as_ref()) {
        system.push_str(&text_content(value)?);
    }
    if let Some(f) = format {
        match f["type"].as_str() {
            Some("text") => {}
            Some("json_object") => {
                system.push_str("\nReply only with a valid JSON object. Do not use Markdown.")
            }
            Some("json_schema") => {
                let schema = &f.get("json_schema").unwrap_or(f)["schema"];
                if !schema.is_object() || f["strict"] == true || f["json_schema"]["strict"] == true
                {
                    return Err(ApiError::bad_request(
                        "Gemma requires an object schema and supports prompt guidance only (strict must be false)",
                    ));
                }
                system.push_str(&format!(
                    "\nReply only with valid JSON matching this schema, without Markdown: {schema}"
                ));
            }
            _ => return Err(ApiError::bad_request("unsupported response format")),
        }
    }
    Ok((thinking, system))
}

fn text_content(value: &Value) -> Result<String, ApiError> {
    if let Some(text) = value.as_str() {
        return Ok(text.to_owned());
    }
    let parts = value
        .as_array()
        .filter(|a| a.len() <= 128)
        .ok_or_else(|| ApiError::bad_request("expected text or text blocks"))?;
    parts
        .iter()
        .map(|p| {
            p["text"]
                .as_str()
                .ok_or_else(|| ApiError::bad_request("expected text block"))
        })
        .collect::<Result<Vec<_>, _>>()
        .map(|v| v.join("\n"))
}

pub(super) fn messages(
    req: &Request,
    api: Api,
    no_vision: bool,
) -> Result<Vec<ChatMessage>, ApiError> {
    let input;
    let values = if api == Api::Responses {
        if req.input.is_string() {
            input = vec![json!({"role":"user","content":req.input})];
            &input
        } else {
            req.input
                .as_array()
                .ok_or_else(|| ApiError::bad_request("expected input string or items"))?
        }
    } else {
        &req.messages
    };
    let (thinking, mut system) = system_prompt(req)?;
    let mut turns = parse_messages(values, no_vision)?;
    while turns.first().is_some_and(|m| m.role == "system") {
        let message = turns.remove(0);
        if let ChatContent::Text(text) = message.content {
            if !system.is_empty() && !system.ends_with('\n') {
                system.push('\n');
            }
            system.push_str(&text);
        }
    }
    let mut system_parts = Vec::new();
    if thinking {
        push_control(&mut system_parts, THINK);
        push_text(&mut system_parts, "\n");
    }
    let trimmed = system.trim();
    if !trimmed.is_empty() {
        push_text(&mut system_parts, trimmed);
    }
    append_declarations(req, &mut system_parts)?;
    if !system_parts.is_empty() {
        turns.insert(
            0,
            ChatMessage {
                role: "system".into(),
                content: ChatContent::Parts(system_parts),
            },
        );
    }
    Ok(turns)
}

#[derive(Default)]
struct History {
    calls: HashMap<String, String>,
    turns: Vec<ChatMessage>,
    images: usize,
}

impl History {
    fn push_call(&mut self, call: &Value, parts: &mut Vec<ContentPart>) -> Result<(), ApiError> {
        let f = call.get("function").unwrap_or(call);
        let n = name(&f["name"])?;
        let id = call
            .get("call_id")
            .or_else(|| call.get("id"))
            .and_then(Value::as_str)
            .unwrap_or(n);
        self.calls.insert(id.into(), n.into());
        let args = f.get("arguments").unwrap_or(&f["input"]);
        let parsed;
        let args = if let Some(s) = args.as_str() {
            parsed = serde_json::from_str(s)
                .map_err(|_| ApiError::bad_request("invalid function arguments"))?;
            &parsed
        } else {
            args
        };
        if !args.is_object() {
            return Err(ApiError::bad_request(
                "function arguments must be an object",
            ));
        }
        push_control(parts, CALL_OPEN);
        push_text(parts, &format!("call:{n}"));
        push_native(parts, args);
        push_control(parts, CALL_CLOSE);
        Ok(())
    }

    fn result(&mut self, item: &Value) -> Result<(), ApiError> {
        let id = ["tool_use_id", "tool_call_id", "call_id"]
            .iter()
            .find_map(|k| item[*k].as_str())
            .unwrap_or_default();
        let n = match self.calls.get(id) {
            Some(n) => n.as_str(),
            None => name(&item["name"])?,
        };
        let value = item.get("output").unwrap_or(&item["content"]);
        let mut parts = Vec::new();
        push_control(&mut parts, RESP_OPEN);
        push_text(&mut parts, &format!("response:{n}"));
        if value.is_object() {
            push_native(&mut parts, value);
        } else {
            push_native(&mut parts, &json!({"value":text_content(value)?}));
        }
        push_control(&mut parts, RESP_CLOSE);
        self.turns.push(ChatMessage {
            role: "tool".into(),
            content: ChatContent::Parts(parts),
        });
        Ok(())
    }
}

pub(super) fn parse_messages(
    values: &[Value],
    no_vision: bool,
) -> Result<Vec<ChatMessage>, ApiError> {
    if values.is_empty() || values.len() > 256 {
        return Err(ApiError::bad_request("expected 1 to 256 messages"));
    }
    let mut history = History::default();
    for item in values {
        let role = match (item["type"].as_str(), item["role"].as_str()) {
            (Some("function_call_output"), _) | (_, Some("tool")) => {
                history.result(item)?;
                continue;
            }
            (Some("function_call"), _) => {
                let mut parts = Vec::new();
                history.push_call(item, &mut parts)?;
                history.turns.push(ChatMessage {
                    role: "assistant".into(),
                    content: ChatContent::Parts(parts),
                });
                continue;
            }
            (_, Some("developer" | "system")) => {
                history.turns.push(ChatMessage {
                    role: "system".into(),
                    content: ChatContent::Text(text_content(&item["content"])?),
                });
                continue;
            }
            (_, Some(r @ ("assistant" | "user"))) => r,
            _ => return Err(ApiError::bad_request("unsupported message role")),
        };
        let mut parts = Vec::new();
        if role == "assistant"
            && let Some(t) = item["reasoning_content"]
                .as_str()
                .or_else(|| item["reasoning"].as_str())
        {
            push_thought(&mut parts, t);
        }
        if let Some(calls) = item.get("tool_calls").filter(|v| !v.is_null()) {
            for call in calls
                .as_array()
                .filter(|a| a.len() <= 128 && role == "assistant")
                .ok_or_else(|| ApiError::bad_request("invalid tool_calls"))?
            {
                history.push_call(call, &mut parts)?;
            }
        }
        match &item["content"] {
            Value::Null if !parts.is_empty() => {}
            Value::String(s) => parts.push(ContentPart::Text(s.trim().to_owned())),
            Value::Array(blocks) if !blocks.is_empty() && blocks.len() <= 128 => {
                for block in blocks {
                    match block["type"].as_str() {
                        Some("tool_result") if role == "user" => history.result(block)?,
                        Some("tool_use") if role == "assistant" => {
                            history.push_call(block, &mut parts)?
                        }
                        Some("thinking") if role == "assistant" => push_thought(
                            &mut parts,
                            block["thinking"]
                                .as_str()
                                .ok_or_else(|| ApiError::bad_request("expected thinking text"))?,
                        ),
                        _ => parts.push(parse_part(block, no_vision, &mut history.images)?),
                    }
                }
            }
            _ => return Err(ApiError::bad_request("invalid message content")),
        }
        if !parts.is_empty() {
            history.turns.push(ChatMessage {
                role: role.into(),
                content: ChatContent::Parts(parts),
            });
        }
    }
    Ok(history.turns)
}

fn push_thought(parts: &mut Vec<ContentPart>, t: &str) {
    push_control(parts, CHANNEL_OPEN);
    push_text(parts, &format!("thought\n{t}\n"));
    push_control(parts, CHANNEL_CLOSE);
}
