//! Project the same ordered output blocks into JSON replies and incremental SSE events.
use serde_json::{Value, json};
use uuid::Uuid;

use super::{Api, GenerationResult, decode::Delta, unix_timestamp};

pub(super) struct Output {
    api: Api,
    id: String,
    model: String,
    created: u64,
    input: usize,
    usage: bool,
    blocks: Vec<Value>,
    calls: usize,
    sequence: usize,
    streaming: bool,
    events: String,
}

impl Output {
    pub(super) fn new(api: Api, model: String, input: usize, usage: bool, streaming: bool) -> Self {
        let prefix = match api {
            Api::Chat => "chatcmpl",
            Api::Messages => "msg",
            Api::Responses => "resp",
            _ => "cmpl",
        };
        let id = format!("{prefix}_{}", Uuid::new_v4().simple());
        let mut out = Self {
            api,
            id,
            model,
            created: unix_timestamp(),
            input,
            usage,
            blocks: vec![],
            calls: 0,
            sequence: 0,
            streaming,
            events: String::new(),
        };
        if streaming {
            match api {
                Api::Messages => {
                    out.send("message_start", json!({"message":out.message(None,None,0)}))
                }
                Api::Chat => out.chunk(json!({"role":"assistant"}), None),
                Api::Responses => {
                    for event in ["response.created", "response.in_progress"] {
                        out.send(event, json!({"response":out.envelope("in_progress",0)}));
                    }
                }
                _ => {}
            }
        }
        out
    }

    pub(super) fn take(&mut self) -> String {
        std::mem::take(&mut self.events)
    }

    fn send(&mut self, event: &str, mut body: Value) {
        if !event.is_empty() {
            body["type"] = event.into();
            self.events.push_str(&format!("event: {event}\n"));
        }
        if self.api == Api::Responses {
            body["sequence_number"] = self.sequence.into();
            self.sequence += 1;
        }
        self.events.push_str(&format!("data: {body}\n\n"));
    }

    fn chunk(&mut self, delta: Value, finish: Option<&str>) {
        let choice = if self.api == Api::Completion {
            json!({"index":0,"text":delta,"logprobs":null,"finish_reason":finish})
        } else {
            json!({"index":0,"delta":delta,"finish_reason":finish})
        };
        self.send("", self.openai(vec![choice], None));
    }

    fn openai(&self, choices: Vec<Value>, usage: Option<Value>) -> Value {
        let kind = match self.api {
            Api::Completion => "text_completion",
            _ if self.streaming => "chat.completion.chunk",
            _ => "chat.completion",
        };
        let mut result = json!({"id":self.id,"model":self.model,"object":kind,"created":self.created,"choices":choices});
        if usage.is_some() || self.usage {
            result["usage"] = usage.unwrap_or_default();
        }
        result
    }

    fn message(&self, reason: Option<&str>, stop: Option<&str>, tokens: usize) -> Value {
        json!({"id":self.id,"type":"message","role":"assistant","model":self.model,"content":self.blocks,"stop_reason":reason,"stop_sequence":stop,"usage":{"input_tokens":self.input,"output_tokens":tokens}})
    }

    fn item(&self, i: usize, done: bool) -> Value {
        let block = &self.blocks[i];
        let status = if done { "completed" } else { "in_progress" };
        let id = format!("{}_{}", self.id, i);
        match block["type"].as_str() {
            Some("tool_use") => {
                json!({"id":id,"type":"function_call","call_id":block["id"],"name":block["name"],"arguments":if done{block["input"].to_string()}else{String::new()},"status":status})
            }
            Some("thinking") => {
                json!({"id":id,"type":"reasoning","summary":if done{json!([{"type":"summary_text","text":block["thinking"]}])}else{json!([])}})
            }
            _ => {
                json!({"id":id,"type":"message","role":"assistant","status":status,"content":if done{json!([{"type":"output_text","text":block["text"],"annotations":[]}])}else{json!([])}})
            }
        }
    }

    fn envelope(&self, status: &str, tokens: usize) -> Value {
        let incomplete = (status == "incomplete").then(|| json!({"reason":"max_output_tokens"}));
        let output = (0..self.blocks.len())
            .map(|i| self.item(i, true))
            .collect::<Vec<_>>();
        let text = self
            .blocks
            .iter()
            .filter_map(|b| b["text"].as_str())
            .collect::<String>();
        json!({
            "id":self.id, "object":"response", "created_at":self.created, "status":status,
            "model":self.model, "error":null, "incomplete_details":incomplete,
            "output":output, "output_text":text, "previous_response_id":null,
            "usage":{"input_tokens":self.input,"output_tokens":tokens,"total_tokens":self.input+tokens}
        })
    }

    fn close(&mut self) {
        let Some(i) = self.blocks.len().checked_sub(1) else {
            return;
        };
        match self.api {
            Api::Messages => self.send("content_block_stop", json!({"index":i})),
            Api::Responses => {
                let item = self.item(i, true);
                let mut data = json!({"item_id":item["id"],"output_index":i});
                match item["type"].as_str() {
                    Some("function_call") => {
                        data["arguments"] = item["arguments"].clone();
                        self.send("response.function_call_arguments.done", data);
                    }
                    Some("reasoning") => {
                        data["summary_index"] = 0.into();
                        data["text"] = item["summary"][0]["text"].clone();
                        self.send("response.reasoning_summary_text.done", data);
                        self.send("response.reasoning_summary_part.done",json!({"item_id":item["id"],"output_index":i,"summary_index":0,"part":item["summary"][0]}));
                    }
                    _ => {
                        data["content_index"] = 0.into();
                        data["text"] = item["content"][0]["text"].clone();
                        self.send("response.output_text.done", data);
                        self.send("response.content_part.done",json!({"item_id":item["id"],"output_index":i,"content_index":0,"part":item["content"][0]}));
                    }
                }
                self.send(
                    "response.output_item.done",
                    json!({"output_index":i,"item":item}),
                );
            }
            _ => {}
        }
    }

    pub(super) fn push(&mut self, delta: Delta) {
        let (kind, text) = match &delta {
            Delta::Text(t) => ("text", t.as_str()),
            Delta::Thinking(t) => ("thinking", t.as_str()),
            Delta::Call(_, _) => ("tool_use", ""),
        };
        let fresh = kind == "tool_use" || self.blocks.last().is_none_or(|b| b["type"] != kind);
        if fresh {
            if self.streaming {
                self.close();
            }
            let block = match &delta {
                Delta::Call(name, _) => {
                    json!({"type":kind,"id":format!("call_{}_{}",self.id,self.calls),"name":name,"input":{}})
                }
                _ => json!({"type":kind,(kind):""}),
            };
            let i = self.blocks.len();
            self.blocks.push(block);
            if self.streaming {
                match self.api {
                    Api::Messages => self.send(
                        "content_block_start",
                        json!({"index":i,"content_block":self.blocks[i]}),
                    ),
                    Api::Responses => {
                        let item = self.item(i, false);
                        self.send(
                            "response.output_item.added",
                            json!({"output_index":i,"item":item}),
                        );
                        if kind == "text" {
                            self.send("response.content_part.added",json!({"output_index":i,"item_id":item["id"],"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}));
                        }
                        if kind == "thinking" {
                            self.send("response.reasoning_summary_part.added",json!({"output_index":i,"item_id":item["id"],"summary_index":0,"part":{"type":"summary_text","text":""}}));
                        }
                    }
                    _ => {}
                }
            }
        }
        let i = self.blocks.len() - 1;
        let block = &mut self.blocks[i];
        if let Delta::Call(_, args) = &delta {
            block["input"] = args.clone();
            self.calls += 1;
        } else if let Value::String(s) = &mut block[kind] {
            s.push_str(text);
        }
        if !self.streaming {
            return;
        }
        match self.api {
            Api::Chat => {
                let d = match &delta {
                    Delta::Call(_, _) => {
                        json!({"tool_calls":[Self::tool(block,Some(self.calls-1))]})
                    }
                    Delta::Thinking(_) => json!({"reasoning_content":text}),
                    _ => json!({"content":text}),
                };
                self.chunk(d, None);
            }
            Api::Completion => self.chunk(json!(text), None),
            Api::Messages => {
                let d = match delta {
                    Delta::Call(_, ref args) => {
                        json!({"type":"input_json_delta","partial_json":args.to_string()})
                    }
                    _ => json!({"type":format!("{kind}_delta"),(kind):text}),
                };
                self.send("content_block_delta", json!({"index":i,"delta":d}));
            }
            Api::Responses => {
                let mut data =
                    json!({"output_index":i,"item_id":format!("{}_{}",self.id,i),"delta":text});
                let event = match delta {
                    Delta::Call(_, ref args) => {
                        data["delta"] = args.to_string().into();
                        "response.function_call_arguments.delta"
                    }
                    Delta::Thinking(_) => {
                        data["summary_index"] = 0.into();
                        "response.reasoning_summary_text.delta"
                    }
                    _ => {
                        data["content_index"] = 0.into();
                        "response.output_text.delta"
                    }
                };
                self.send(event, data);
            }
            Api::Count => {}
        }
    }

    fn tool(block: &Value, index: Option<usize>) -> Value {
        let mut tool = json!({"id":block["id"],"type":"function","function":{"name":block["name"],"arguments":block["input"].to_string()}});
        if let Some(i) = index {
            tool["index"] = i.into();
        }
        tool
    }

    pub(super) fn finish(&mut self, g: &GenerationResult, stop: Option<&str>) -> Value {
        if self.streaming {
            self.close();
        }
        let tokens = g.completion_tokens;
        let length = g.finish_reason == "length";
        match self.api {
            Api::Messages => {
                let reason = if self.calls > 0 {
                    "tool_use"
                } else if length {
                    "max_tokens"
                } else if stop.is_some() {
                    "stop_sequence"
                } else {
                    "end_turn"
                };
                let stop = stop.filter(|_| reason == "stop_sequence");
                if self.streaming {
                    self.send("message_delta",json!({"delta":{"stop_reason":reason,"stop_sequence":stop},"usage":{"output_tokens":tokens}}));
                    self.send("message_stop", json!({}));
                }
                self.message(Some(reason), stop, tokens)
            }
            Api::Responses => {
                let status = if length { "incomplete" } else { "completed" };
                let envelope = self.envelope(status, tokens);
                if self.streaming {
                    self.send(&format!("response.{status}"), json!({"response":envelope}));
                }
                envelope
            }
            _ => {
                let reason = if self.calls > 0 {
                    "tool_calls"
                } else {
                    &g.finish_reason
                };
                let usage = json!({"prompt_tokens":self.input,"completion_tokens":tokens,"total_tokens":tokens+self.input});
                if self.streaming {
                    self.chunk(
                        if self.api == Api::Completion {
                            json!("")
                        } else {
                            json!({})
                        },
                        Some(reason),
                    );
                    if self.usage {
                        self.send("", self.openai(vec![], Some(usage)));
                    }
                    self.events.push_str("data: [DONE]\n\n");
                    return Value::Null;
                }
                let mut choice = json!({"index":0,"finish_reason":reason});
                if self.api == Api::Completion {
                    choice["text"] = g.text.clone().into();
                    choice["logprobs"] = Value::Null;
                } else {
                    let collect = |key: &str| {
                        self.blocks
                            .iter()
                            .filter_map(|b| b[key].as_str())
                            .collect::<String>()
                    };
                    let text = collect("text");
                    let reasoning = collect("thinking");
                    let mut message = json!({"role":"assistant","content":(!text.is_empty()||self.calls==0).then_some(text)});
                    if !reasoning.is_empty() {
                        message["reasoning_content"] = reasoning.into();
                    }
                    if self.calls > 0 {
                        message["tool_calls"] = Value::Array(
                            self.blocks
                                .iter()
                                .filter(|b| b["type"] == "tool_use")
                                .map(|b| Self::tool(b, None))
                                .collect(),
                        );
                    }
                    choice["message"] = message;
                }
                self.openai(vec![choice], Some(usage))
            }
        }
    }
}
