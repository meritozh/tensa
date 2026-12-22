//! Protocol fixtures independent of GPU availability.
use super::prompt::parse_messages;
use super::*;
use gemma4_rs::ChatContent;

fn generation() -> GenerationResult {
    GenerationResult {
        text: "ok".into(),
        prompt_tokens: 17,
        completion_tokens: 5,
        ttft_secs: 0.1,
        decode_secs: 0.2,
        generation_tps: 20.0,
        finish_reason: "stop".into(),
    }
}

fn reply(api: Api, streaming: bool) -> (Value, String) {
    let mut output = Output::new(api, "gemma".into(), 17, true, streaming);
    let mut decoder = Decoder::default();
    let text = concat!(
        "<|channel>thought\nwhy<channel|>ok",
        r#"<|tool_call>call:lookup{city:<|"|>上海<|"|>,opts:{ids:[1,2],flag:true}}<tool_call|>"#
    );
    for ch in text.chars() {
        for delta in decoder.push(&ch.to_string(), false) {
            output.push(delta);
        }
    }
    for delta in decoder.push("", true) {
        output.push(delta);
    }
    (output.finish(&generation(), None), output.take())
}

#[test]
fn test_should_stream_ordered_anthropic_blocks() -> anyhow::Result<()> {
    let (_, stream) = reply(Api::Messages, true);
    let events = stream
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .map(serde_json::from_str)
        .collect::<Result<Vec<Value>, _>>()?;
    assert_eq!(
        events
            .iter()
            .filter_map(|e| e["type"].as_str())
            .collect::<Vec<_>>(),
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    assert_eq!(events[0]["message"]["usage"]["input_tokens"], 17);
    assert_eq!(events[2]["delta"]["type"], "thinking_delta");
    assert_eq!(events[7]["delta"]["type"], "text_delta");
    assert_eq!(events[10]["index"], 2);
    assert_eq!(events[11]["delta"]["type"], "input_json_delta");
    assert_eq!(events[13]["delta"]["stop_reason"], "tool_use");
    assert_eq!(events[13]["usage"]["output_tokens"], 5);
    let (body, _) = reply(Api::Messages, false);
    assert_eq!(body["content"][0]["thinking"], "why");
    assert_eq!(body["content"][1]["text"], "ok");
    assert_eq!(
        body["content"][2]["input"],
        json!({"city":"上海","opts":{"ids":[1,2],"flag":true}})
    );
    Ok(())
}

#[test]
fn test_should_return_stop_reasons_and_sequences() {
    for (finish, stop, expected) in [
        ("stop", None, "end_turn"),
        ("length", None, "max_tokens"),
        ("stop", Some("END"), "stop_sequence"),
    ] {
        let mut output = Output::new(Api::Messages, "g".into(), 17, false, true);
        let mut g = generation();
        g.finish_reason = finish.into();
        let message = output.finish(&g, stop);
        assert_eq!(message["stop_reason"], expected);
        assert_eq!(message["stop_sequence"], json!(stop));
        assert!(output.take().contains(expected));
    }
}

#[test]
fn test_should_emit_openai_reasoning_tools_usage_and_responses() {
    let (chat, _) = reply(Api::Chat, false);
    let choice = &chat["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["reasoning_content"], "why");
    assert_eq!(choice["message"]["content"], "ok");
    assert_eq!(
        choice["message"]["tool_calls"][0]["function"]["name"],
        "lookup"
    );
    let (_, stream) = reply(Api::Chat, true);
    for key in [
        "reasoning_content",
        "tool_calls",
        "lookup",
        "total_tokens",
        "[DONE]",
    ] {
        assert!(stream.contains(key));
    }
    let (response, _) = reply(Api::Responses, false);
    assert_eq!(response["output"][0]["summary"][0]["text"], "why");
    assert_eq!(response["output"][1]["content"][0]["text"], "ok");
    assert_eq!(response["output"][2]["type"], "function_call");
    let (_, stream) = reply(Api::Responses, true);
    for event in [
        "response.created",
        "response.reasoning_summary_text.delta",
        "response.output_text.delta",
        "response.function_call_arguments.done",
        "response.completed",
    ] {
        assert!(stream.contains(event));
    }
    let mut raw = Output::new(Api::Completion, "g".into(), 17, true, true);
    raw.push(Delta::Text("ok".into()));
    raw.finish(&generation(), None);
    let stream = raw.take();
    assert!(stream.contains(r#""text":"ok""#) && stream.ends_with("data: [DONE]\n\n"));
}

fn render_content(content: &ChatContent) -> String {
    match content {
        ChatContent::Text(s) => s.clone(),
        ChatContent::Parts(parts) => parts
            .iter()
            .map(|p| match p {
                ContentPart::Text(t) | ContentPart::Control(t) => t.as_str(),
                ContentPart::Image(_) => "<|image|>",
            })
            .collect(),
    }
}

fn control_tokens(content: &ChatContent) -> Vec<&str> {
    match content {
        ChatContent::Text(_) => vec![],
        ChatContent::Parts(parts) => parts
            .iter()
            .filter_map(|p| match p {
                ContentPart::Control(t) => Some(t.as_str()),
                _ => None,
            })
            .collect(),
    }
}

#[test]
fn test_should_render_tool_declarations_and_history() -> Result<(), ApiError> {
    let req = Request {
        system: Some(json!([{"type":"text","text":"system"}])),
        tools: vec![
            json!({"type":"function","function":{"name":"lookup","description":"find","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}),
        ],
        tool_choice: json!({"type":"function","function":{"name":"lookup"}}),
        messages: vec![
            json!({"role":"assistant","content":null,"tool_calls":[{"id":"a","function":{"name":"lookup","arguments":"{}"}}]}),
            json!({"role":"tool","tool_call_id":"a","content":"done"}),
        ],
        ..Request::default()
    };
    let turns = prompt::messages(&req, Api::Chat, false)?;
    assert!(render_content(&turns[0].content).contains(
        r#"<|tool>declaration:lookup{description:<|"|>find<|"|>,parameters:{properties:{city:{type:<|"|>STRING<|"|>}},type:<|"|>OBJECT<|"|>}}<tool|>"#
    ));
    assert_eq!(
        control_tokens(&turns[0].content),
        vec![
            "<|tool>", r#"<|"|>"#, r#"<|"|>"#, r#"<|"|>"#, r#"<|"|>"#, r#"<|"|>"#, r#"<|"|>"#,
            "<tool|>"
        ]
    );
    assert_eq!(
        control_tokens(&turns[1].content),
        vec!["<|tool_call>", "<tool_call|>"]
    );
    assert_eq!(
        render_content(&turns[2].content),
        r#"<|tool_response>response:lookup{value:<|"|>done<|"|>}<tool_response|>"#
    );
    assert_eq!(
        control_tokens(&turns[2].content),
        vec![
            "<|tool_response>",
            r#"<|"|>"#,
            r#"<|"|>"#,
            "<tool_response|>"
        ]
    );
    let anthropic = Request {
        messages: vec![
            json!({"role":"assistant","content":[{"type":"thinking","thinking":"hmm"},{"type":"tool_use","name":"lookup","id":"a","input":{}}]}),
            json!({"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":[{"type":"text","text":"done"}]}]}),
        ],
        ..req
    };
    let history = prompt::messages(&anthropic, Api::Count, false)?;
    assert_eq!(history[2].role, "tool");
    assert_eq!(
        control_tokens(&history[1].content),
        vec!["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>"]
    );
    Ok(())
}

#[test]
fn test_should_validate_stops_and_generation_controls() -> Result<(), ApiError> {
    for stop in [json!("END"), json!(["END"])] {
        let req = Request {
            stop,
            max_completion_tokens: Some(8192),
            ..Request::default()
        };
        assert_eq!(req.stops()?, ["END"]);
        assert_eq!(req.options()?.max_tokens, 8192);
    }
    assert!(
        Request {
            stop: json!([""]),
            ..Request::default()
        }
        .stops()
        .is_err()
    );
    let cancel = Arc::new(AtomicBool::new(false));
    let guard = RequestGuard(cancel.clone());
    drop(guard);
    assert!(cancel.load(Ordering::Acquire));
    Ok(())
}

#[test]
fn preserves_interleaved_image_formats() -> Result<(), ApiError> {
    let uri = "data:image/png;base64,YQ==";
    let messages = parse_messages(
        &[json!({"role":"user","content":[
            {"type":"text","text":"before"},
            {"type":"image_url","image_url":{"url":uri}},
            {"type":"text","text":"between"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"Yg=="}},
            {"type":"image_url","image_url":uri}
        ]})],
        false,
    )?;
    assert!(
        matches!(messages.first().map(|m| &m.content), Some(ChatContent::Parts(parts))
            if matches!(parts.as_slice(), [ContentPart::Text(a),ContentPart::Image(b),ContentPart::Text(c),ContentPart::Image(d),ContentPart::Image(e)]
                if a == "before" && b == uri && c == "between" && d == "Yg==" && e == uri))
    );
    Ok(())
}

#[test]
fn rejects_remote_disabled_and_excess_images_before_loading() {
    let image = json!({"type":"image_url","image_url":"data:image/png;base64,YQ=="});
    let remote = json!({"type":"image_url","image_url":{"url":"https://example.org/a.png"}});
    for (parts, disabled) in [
        (vec![remote], false),
        (vec![image.clone()], true),
        (vec![image; 5], false),
    ] {
        let result = parse_messages(&[json!({"role":"user","content":parts})], disabled);
        assert!(
            matches!(result, Err(error) if error.status == axum::http::StatusCode::BAD_REQUEST)
        );
    }
}

#[test]
fn test_should_render_live_and_completed_gemma4_metrics() {
    let metrics = Arc::new(Gemma4Metrics::new());
    metrics.set_active_gpu_bytes(4_294_967_296);

    let guard = metrics.start_request();
    metrics.record_progress(GenerationProgress {
        prompt_tokens: 120,
        completion_tokens: 1,
        ttft_secs: 0.25,
        decode_secs: 0.0,
        live_decode_tps: 0.0,
        prefill_tps: 480.0,
    });
    metrics.record_progress(GenerationProgress {
        prompt_tokens: 120,
        completion_tokens: 2,
        ttft_secs: 0.25,
        decode_secs: 0.02,
        live_decode_tps: 52.5,
        prefill_tps: 480.0,
    });

    let live_text = metrics.render_prometheus();
    assert!(live_text.contains("gemma4_in_flight_requests 1\n"));
    assert!(live_text.contains("gemma4_tokens_generated_total 2\n"));
    assert!(live_text.contains("gemma4_live_decode_tok_per_sec 52.50\n"));
    assert!(live_text.contains("gemma4_prefill_tok_per_sec 480.00\n"));
    assert!(live_text.contains("gemma4_last_ttft_seconds 0.250000\n"));
    assert!(live_text.contains("gemma4_active_gpu_bytes 4294967296\n"));

    metrics.record_generation(&GenerationResult {
        text: "ok".to_owned(),
        prompt_tokens: 120,
        completion_tokens: 2,
        ttft_secs: 0.25,
        decode_secs: 0.04,
        generation_tps: 50.0,
        finish_reason: "stop".to_owned(),
    });
    drop(guard);

    let idle_text = metrics.render_prometheus();
    assert!(idle_text.contains("gemma4_in_flight_requests 0\n"));
    assert!(idle_text.contains("gemma4_requests_total 1\n"));
    assert!(idle_text.contains("gemma4_prompt_tokens_total 120\n"));
    assert!(idle_text.contains("gemma4_live_decode_tok_per_sec 0.00\n"));
    assert!(idle_text.contains("gemma4_last_decode_tok_per_sec 50.00\n"));
    assert!(idle_text.contains("gemma4_decode_tok_per_sec 50.00\n"));
}

#[test]
fn test_should_apply_guidance_and_named_tool_choice() -> Result<(), ApiError> {
    let mut req = Request {
        input: json!([{"role":"user","content":[{"type":"input_text","text":"weather"}]}]),
        text: json!({"format":{"type":"json_schema","schema":{"type":"object","required":["city"]}}}),
        tools: vec![
            json!({"type":"function","name":"first"}),
            json!({"type":"function","name":"second"}),
        ],
        tool_choice: json!({"type":"function","name":"second"}),
        ..Request::default()
    };
    let turns = prompt::messages(&req, Api::Responses, false)?;
    let system = render_content(&turns[0].content);
    assert!(
        system.contains("city")
            && system.contains("declaration:second")
            && !system.contains("declaration:first")
    );
    req.text["format"]["strict"] = true.into();
    assert!(prompt::messages(&req, Api::Responses, false).is_err());
    req.text = json!({"format":{"type":"json_object"}});
    req.tool_choice = json!("none");
    let turns = prompt::messages(&req, Api::Responses, false)?;
    let system = render_content(&turns[0].content);
    assert!(system.contains("JSON object") && !system.contains("declaration:"));
    Ok(())
}

#[test]
fn test_should_use_gemma4_sampling_defaults_and_allow_greedy_override() -> Result<(), ApiError> {
    let defaults = Request::default().options()?;
    assert!((defaults.temperature - 1.0).abs() < f32::EPSILON);
    assert!((defaults.top_p - 0.95).abs() < f32::EPSILON);
    assert_eq!(defaults.top_k, 64);

    let greedy = Request {
        temperature: Some(0.0),
        top_p: Some(1.0),
        top_k: Some(0),
        ..Request::default()
    }
    .options()?;
    assert!((greedy.temperature - 0.0).abs() < f32::EPSILON);
    assert!((greedy.top_p - 1.0).abs() < f32::EPSILON);
    assert_eq!(greedy.top_k, 0);
    Ok(())
}

#[test]
fn test_should_strip_json_schema_noise_and_keep_template_boundary_for_required_tool_choice()
-> Result<(), ApiError> {
    let req = Request {
        messages: vec![
            json!({"role":"system","content":"Extract metadata.\n"}),
            json!({"role":"user","content":"sample"}),
        ],
        tools: vec![json!({
            "type": "function",
            "function": {
                "name": "submit",
                "description": "Submit extracted data.",
                "parameters": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "title": "LlmContentMetadata",
                    "description": "Schema for Call 2",
                    "type": "object",
                    "additionalProperties": false,
                    "properties": {
                        "tags": {
                            "default": [],
                            "description": "Genre/theme tags",
                            "items": {"type": "string"},
                            "type": "array"
                        },
                        "display_name": {
                            "type": ["string", "null"],
                            "description": "Clean title"
                        }
                    },
                    "required": ["tags"]
                }
            }
        })],
        tool_choice: json!("required"),
        ..Request::default()
    };
    let turns = prompt::messages(&req, Api::Chat, false)?;
    let system = render_content(&turns[0].content);
    assert!(system.starts_with("Extract metadata.<|tool>declaration:submit{"));
    assert!(control_tokens(&turns[0].content).contains(&"<|tool>"));
    assert!(control_tokens(&turns[0].content).contains(&"<tool|>"));
    assert!(control_tokens(&turns[0].content).contains(&r#"<|"|>"#));
    assert!(!system.contains("$schema"));
    assert!(!system.contains("LlmContentMetadata"));
    assert!(!system.contains("default:"));
    assert!(!system.contains("additionalProperties"));
    assert!(!system.contains("You must call one of the declared functions."));
    assert!(system.contains(
        r#"display_name:{description:<|"|>Clean title<|"|>,nullable:true,type:<|"|>STRING<|"|>}"#
    ));
    assert!(system.contains(r#"tags:{description:<|"|>Genre/theme tags<|"|>,items:{type:<|"|>STRING<|"|>},type:<|"|>ARRAY<|"|>}"#));
    assert!(system.contains(r#"required:[<|"|>tags<|"|>]"#));
    Ok(())
}

#[test]
fn test_should_recover_unquoted_scalar_strings_inside_gemma_tool_calls() {
    let mut decoder = Decoder::default();
    let deltas = decoder.push(
        r#"<|tool_call>call:submit{tags:[玄幻,系统,穿越],count:3,ratio:-1.5,ok:true,note:<|"|>a:b,c<|"|>,empty:null}<tool_call|>"#,
        true,
    );
    assert_eq!(
        deltas,
        vec![Delta::Call(
            "submit".into(),
            json!({
                "tags": ["玄幻", "系统", "穿越"],
                "count": 3,
                "ratio": -1.5,
                "ok": true,
                "note": "a:b,c",
                "empty": null,
            })
        )]
    );
}
