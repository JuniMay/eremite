//! The Qwen4-35B-A3B chat format for the Chat Completions and Responses APIs.
//!
//! Renders conversations using segment-scoped control tokens matching
//! `encoding_qwen4.py`, decodes inline base64 image and video data URLs into
//! visual prompt spans (with `<t.f seconds>` frame-pair timestamps for videos),
//! and parses `<think>` / `<tool_call>` output streams through a move-consuming
//! `TokenStateMachine` driven by `StateMachineDriver`.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::body::Body;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use eremite_core::bytes::TokenId;
use eremite_core::model::qwen4::vision::{
    Q4_VIDEO_DEFAULT_FPS, Q4_VIDEO_DEFAULT_MAX_FRAMES, Q4_VIDEO_PAIR_MAGIC,
    decode_video_to_pair_packets,
};
use eremite_core::traits::{StateMachineDriver, TokenStateMachine};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc::UnboundedReceiver;

use super::{
    Api, DEFAULT_MAX_TOKENS, Error, build_error_response, decode_data_url, format_error_json,
    generate_random_id, read_sampling, read_stop_sequences, read_token_limit,
};
use crate::engine;
use crate::worker::{self, Event, FinishReason, Sampling};

/// Default model identifier reported when a config entry omits `id`.
pub const DEFAULT_MODEL_ID: &str = "qwen4-35b-a3b";
/// Human-readable display name shown in model lists and Codex's catalog.
pub const DISPLAY_NAME: &str = "Qwen4-35B-A3B (eremite)";
/// Image placeholder special token expanded by the engine runtime.
pub const IMAGE_TOKEN: &str = "<|image_pad|>";

/// Turn-start control token spelling.
const TOKEN_IM_START: &str = "<|im_start|>";
/// Turn-end control token spelling.
const TOKEN_IM_END: &str = "<|im_end|>";
/// End-of-text stop token spelling.
const TOKEN_ENDOFTEXT: &str = "<|endoftext|>";
/// Reasoning block open control token spelling.
const TOKEN_THINK_OPEN: &str = "<think>";
/// Reasoning block close control token spelling.
const TOKEN_THINK_CLOSE: &str = "</think>";
/// Tool-call open control token spelling.
const TOKEN_TOOL_OPEN: &str = "<tool_call>";
/// Tool-call close control token spelling.
const TOKEN_TOOL_CLOSE: &str = "</tool_call>";
/// Vision block start control token spelling.
const TOKEN_VISION_START: &str = "<|vision_start|>";
/// Vision block end control token spelling.
const TOKEN_VISION_END: &str = "<|vision_end|>";

/// Opening prefix of Qwen4 XML-ish function invocations.
const FN_OPEN_PREFIX: &str = "<function=";
/// Closing tag of Qwen4 XML-ish function invocations.
const FN_CLOSE_TAG: &str = "</function>";
/// Opening prefix of Qwen4 XML-ish tool parameter entries.
const PARAM_OPEN_PREFIX: &str = "<parameter=";
/// Closing tag of Qwen4 XML-ish tool parameter entries.
const PARAM_CLOSE_TAG: &str = "</parameter>";
/// Separator joining Responses API tool namespace and bare function name.
const NAMESPACE_SEP: &str = "::";
/// Prefix identifying inline base64 data URLs.
const DATA_URL_PREFIX: &str = "data:";

/// Default sampling temperature when thinking is enabled.
const THINK_TEMPERATURE: f64 = 1.0;
/// Default nucleus `top_p` when thinking is enabled.
const THINK_TOP_P: f64 = 0.95;
/// Default `top_k` when thinking is enabled or disabled.
const DEFAULT_TOP_K: u32 = 20;
/// Default `min_p` when thinking is enabled or disabled.
const DEFAULT_MIN_P: f64 = 0.0;
/// Default `presence_penalty` when thinking is enabled.
const THINK_PRESENCE_PENALTY: f64 = 0.0;
/// Default `repetition_penalty` when thinking is enabled or disabled.
const DEFAULT_REPETITION_PENALTY: f64 = 1.0;
/// Default sampling temperature when thinking is disabled (`off`).
const NO_THINK_TEMPERATURE: f64 = 0.7;
/// Default nucleus `top_p` when thinking is disabled (`off`).
const NO_THINK_TOP_P: f64 = 0.80;
/// Default `presence_penalty` when thinking is disabled (`off`).
const NO_THINK_PRESENCE_PENALTY: f64 = 1.5;

/// Supported reasoning effort levels for Qwen4-35B-A3B.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    /// Disable reasoning (`<think></think>` prefilled).
    Off,
    /// Low adaptive reasoning effort.
    Low,
    /// High adaptive reasoning effort (default).
    High,
    /// Extra-high adaptive reasoning effort.
    XHigh,
}

impl ReasoningEffort {
    /// Returns Qwen4's canonical lowercase effort string rendered in system turns.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    /// Returns Codex catalog's matching effort string (`"none"` for `Off`).
    pub const fn codex_name(self) -> &'static str {
        match self {
            Self::Off => "none",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    /// Parses a canonical Qwen4 effort string (accepting `"none"` for Responses API callers).
    fn parse(raw: &str, allow_none_alias: bool) -> Result<Self, Error> {
        match raw {
            "off" => Ok(Self::Off),
            "none" if allow_none_alias => Ok(Self::Off),
            "low" => Ok(Self::Low),
            "high" => Ok(Self::High),
            "xhigh" => Ok(Self::XHigh),
            _ => Err(Error::new_bad_request(format!(
                "unsupported reasoning_effort value: {raw:?}, expected one of (\"xhigh\", \"high\", \"low\", \"off\")"
            ))),
        }
    }

    /// Returns true when thinking tokens are suppressed via empty `<think></think>`.
    const fn is_off(self) -> bool {
        matches!(self, Self::Off)
    }

    /// Returns the mode-specific default sampling parameters recommended for Qwen4.
    pub const fn default_sampling(self) -> Sampling {
        if self.is_off() {
            Sampling {
                temperature: NO_THINK_TEMPERATURE,
                top_p: NO_THINK_TOP_P,
                top_k: DEFAULT_TOP_K,
                min_p: DEFAULT_MIN_P,
                presence_penalty: NO_THINK_PRESENCE_PENALTY,
                repetition_penalty: DEFAULT_REPETITION_PENALTY,
                seed: None,
            }
        } else {
            Sampling {
                temperature: THINK_TEMPERATURE,
                top_p: THINK_TOP_P,
                top_k: DEFAULT_TOP_K,
                min_p: DEFAULT_MIN_P,
                presence_penalty: THINK_PRESENCE_PENALTY,
                repetition_penalty: DEFAULT_REPETITION_PENALTY,
                seed: None,
            }
        }
    }
}

/// Validates and reconciles optional `enable_thinking` and `reasoning_effort` controls.
pub fn normalize_thinking_controls(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
    default_effort: ReasoningEffort,
) -> Result<ReasoningEffort, Error> {
    match (enable_thinking, reasoning_effort) {
        (None, None) => Ok(default_effort),
        (None, Some(e)) => Ok(e),
        (Some(false), None | Some(ReasoningEffort::Off)) => Ok(ReasoningEffort::Off),
        (Some(false), Some(e)) => Err(Error::new_bad_request(format!(
            "conflicting thinking settings: enable_thinking=false and reasoning_effort={:?}",
            e.as_str()
        ))),
        (Some(true), None) => Ok(if default_effort.is_off() {
            ReasoningEffort::High
        } else {
            default_effort
        }),
        (Some(true), Some(ReasoningEffort::Off)) => Err(Error::new_bad_request(
            "conflicting thinking settings: enable_thinking=true and reasoning_effort=\"off\"",
        )),
        (Some(true), Some(e)) => Ok(e),
    }
}

/// Served Qwen4-35B-A3B identifier and default reasoning effort for omitted request fields.
#[derive(Clone)]
pub struct Defaults {
    /// Model identifier echoed when a request omits `model`.
    pub model_id: String,
    /// Default reasoning effort applied when a request omits both thinking controls.
    pub effort: ReasoningEffort,
}

impl Defaults {
    /// Creates defaults for `model_id` using Qwen4's standard `"high"` reasoning effort.
    pub fn new(model_id: String) -> Self {
        Self {
            model_id,
            effort: ReasoningEffort::High,
        }
    }
}

/// Returns the conversation role opened by special token `token`, or `None`.
pub fn find_role_of_token(token: &str) -> Option<&'static str> {
    match token {
        TOKEN_IM_START => Some("turn"),
        _ => None,
    }
}

impl super::PreparedChatRequest for PreparedRequest {
    fn summary(&self) -> super::RequestSummary {
        super::RequestSummary {
            message_count: self.message_count,
            tool_count: self.tool_count,
            dropped_tool_count: self.dropped_tool_count,
            is_streamed: self.is_streamed,
        }
    }

    fn describe_thinking(&self) -> String {
        format!("reasoning effort {}", self.effort.as_str())
    }

    fn to_worker_request(
        &self,
        model_index: usize,
        note: String,
    ) -> Result<worker::Request, Error> {
        Ok(worker::Request {
            model_index,
            prompt: self.prompt.clone(),
            media: self.media.clone(),
            sampling: self.sampling,
            max_tokens: self.max_tokens,
            note,
        })
    }
}

impl super::ChatFormat for Defaults {
    type Prepared = PreparedRequest;

    fn role_of_token(token: &str) -> Option<&'static str> {
        find_role_of_token(token)
    }

    fn prepare(
        &self,
        body: &[u8],
        tokenizer: engine::Tokenizer,
        api: Api,
    ) -> Result<PreparedRequest, Error> {
        prepare_request(body, self, tokenizer, api)
    }

    fn stream(
        request: PreparedRequest,
        cancel: worker::CancelGuard,
        events: UnboundedReceiver<Event>,
        keepalive: Duration,
    ) -> Response {
        stream_response(request, cancel, events, keepalive)
    }

    fn collect(
        request: PreparedRequest,
        cancel: worker::CancelGuard,
        events: UnboundedReceiver<Event>,
    ) -> impl std::future::Future<Output = Response> + Send {
        collect_response(request, cancel, events)
    }
}

/// Normalized conversation role accepted by Qwen4's chat protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// System or developer instruction turn.
    System,
    /// End-user turn.
    User,
    /// Assistant reply turn.
    Assistant,
    /// Tool execution output turn.
    Tool,
}

/// One element inside a normalized message content list.
#[derive(Clone, Debug)]
enum ContentPart {
    /// Plain UTF-8 text serialized strictly as non-special data.
    Text(String),
    /// Decoded still-image bytes sent verbatim to `qwen4_prepare_media`.
    Image(Vec<u8>),
    /// Pre-decoded video two-frame RGB24 blocks with midpoint timestamps in seconds.
    Video(Vec<(Vec<u8>, f64)>),
}

/// Normalized historical assistant tool invocation.
#[derive(Clone, Debug)]
struct ToolCallInput {
    /// Optional opaque call identifier used to align following tool responses.
    id: Option<String>,
    /// Function name rendered inside `<function=...>`.
    name: String,
    /// Ordered `(parameter_name, raw_text_value)` pairs preserving request key order.
    params: Vec<(String, String)>,
}

/// One normalized conversation message prior to segment rendering.
#[derive(Clone, Debug)]
struct Message {
    /// Normalized turn role (`developer` mapped to `System`).
    role: Role,
    /// Optional call identifier associating a `Tool` message with a prior tool call.
    tool_call_id: Option<String>,
    /// Optional historical reasoning text for an `Assistant` turn.
    reasoning_content: String,
    /// Ordered text and media content parts.
    parts: Vec<ContentPart>,
    /// Historical tool invocations attached to an `Assistant` turn.
    tool_calls: Vec<ToolCallInput>,
}

/// Round-trip metadata preserved for Responses API custom and namespaced tools.
#[derive(Clone, Debug, Default)]
struct ResponsesToolMeta {
    /// Tool names declared with `type: "custom"` (emitted as `custom_tool_call`).
    custom_tools: HashSet<String>,
    /// Map from rendered `"namespace::name"` back to `(namespace, name)`.
    namespaced_tools: HashMap<String, (String, String)>,
}

/// One tagged output chunk produced while rendering a Qwen4 prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RenderSegment {
    /// UTF-8 text chunk.
    text: String,
    /// When true, added control tokens are recognized; when false, encoded as plain text.
    allow_special: bool,
}

/// Validated, rendered, and tokenized Qwen4 request awaiting worker execution.
pub struct PreparedRequest {
    /// Origin OpenAI API (`ChatCompletions` or `Responses`).
    api: Api,
    /// Model identifier echoed in response payloads.
    model_id: String,
    /// Whether the client requested server-sent event streaming.
    pub is_streamed: bool,
    /// Whether Chat Completions SSE should emit a trailing usage chunk.
    include_usage: bool,
    /// Client-requested stop sequences terminating visible text generation.
    stop: Vec<String>,
    /// Effective reasoning effort governing prefilled `<think>` and parser start state.
    effort: ReasoningEffort,
    /// Effective sampling configuration.
    sampling: Sampling,
    /// Maximum output tokens to generate.
    max_tokens: i64,
    /// Borrowed model tokenizer handle.
    tokenizer: engine::Tokenizer,
    /// Expanded token stream with `<|image_pad|>` placeholders for each visual block.
    prompt: Vec<i32>,
    /// Encoded image files and `Q4VPAIR` video frame-pair packets in prompt order.
    media: Vec<Vec<u8>>,
    /// Number of input messages or Responses items parsed from JSON.
    message_count: usize,
    /// Number of declared tools included in the prompt.
    tool_count: usize,
    /// Number of unsupported Responses tools dropped.
    dropped_tool_count: usize,
    /// Responses API custom/namespaced tool lookup metadata.
    tool_meta: ResponsesToolMeta,
}

/// Formats any JSON value to text matching `encoding_qwen4.py`'s `_as_text`.
fn json_value_as_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// Collapses `reasoning_content` (string or parts array) to plain text.
fn reasoning_value_to_text(value: Option<&Value>) -> String {
    let Some(v) = value else {
        return String::new();
    };
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                match item {
                    Value::String(s) => out.push_str(s),
                    Value::Object(obj) => {
                        let ty = obj.get("type").and_then(Value::as_str);
                        if matches!(ty, None | Some("text" | "reasoning_text" | "input_text")) {
                            if let Some(t) = obj.get("text").and_then(Value::as_str) {
                                out.push_str(t);
                            }
                        } else {
                            out.push_str(&json_value_as_text(item));
                        }
                    }
                    other => out.push_str(&json_value_as_text(other)),
                }
            }
            out
        }
        other => json_value_as_text(other),
    }
}

/// Extracts an optional boolean flag from `root[key]` or `chat_template_kwargs[key]`.
fn read_optional_bool(
    root: &Map<String, Value>,
    template_kwargs: Option<&Map<String, Value>>,
    key: &str,
) -> Result<Option<bool>, Error> {
    let raw = root
        .get(key)
        .or_else(|| template_kwargs.and_then(|kw| kw.get(key)));
    match raw {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(Error::new_bad_request(format!(
            "unsupported {key} value: expected boolean or null"
        ))),
    }
}

/// Decodes a base64 image data URL and rejects spoofed internal video-pair magic headers.
fn decode_image_url(url: &str) -> Result<Vec<u8>, Error> {
    if !url.starts_with(DATA_URL_PREFIX) {
        return Err(Error::new_bad_request(
            "image inputs require an inline base64 data URL",
        ));
    }
    let bytes = decode_data_url(url)?;
    if bytes.starts_with(Q4_VIDEO_PAIR_MAGIC) {
        return Err(Error::new_bad_request("invalid image payload header"));
    }
    Ok(bytes)
}

/// Decodes a base64 video data URL via AVFoundation into `Q4VPAIR` packets and timestamps.
fn decode_video_url(url: &str, fps: i32, max_frames: i32) -> Result<Vec<(Vec<u8>, f64)>, Error> {
    if !url.starts_with(DATA_URL_PREFIX) {
        return Err(Error::new_bad_request(
            "video inputs require an inline base64 data URL",
        ));
    }
    let bytes = decode_data_url(url)?;
    decode_video_to_pair_packets(&bytes, fps, max_frames, None)
        .map_err(|err| Error::new_bad_request(format!("cannot decode video input: {err}")))
}

/// Extracts optional integer field `key` when positive, or returns `default`.
fn read_positive_i32(obj: &Map<String, Value>, key: &str, default: i32) -> i32 {
    obj.get(key)
        .and_then(Value::as_i64)
        .filter(|&v| v > 0 && v <= i64::from(i32::MAX))
        .map_or(default, |v| v as i32)
}

/// Parses OpenAI multipart or string message `content` into normalized `ContentPart` entries.
fn parse_content_parts(value: Option<&Value>) -> Result<Vec<ContentPart>, Error> {
    let Some(v) = value else {
        return Ok(Vec::new());
    };
    match v {
        Value::Null => Ok(Vec::new()),
        Value::String(s) => Ok(if s.is_empty() {
            Vec::new()
        } else {
            vec![ContentPart::Text(s.clone())]
        }),
        Value::Array(items) => {
            let mut parts = Vec::with_capacity(items.len());
            for item in items {
                if let Some(s) = item.as_str() {
                    parts.push(ContentPart::Text(s.to_string()));
                    continue;
                }
                let Some(obj) = item.as_object() else {
                    return Err(Error::new_bad_request(
                        "content array items must be strings or objects",
                    ));
                };
                let ptype = obj.get("type").and_then(Value::as_str).unwrap_or("");
                match ptype {
                    "text" | "input_text" | "output_text" => {
                        let text = obj.get("text").and_then(Value::as_str).ok_or_else(|| {
                            Error::new_bad_request("text part missing string text")
                        })?;
                        parts.push(ContentPart::Text(text.to_string()));
                    }
                    "image" | "image_url" | "input_image" => {
                        let url = obj
                            .get("image_url")
                            .and_then(|u| {
                                u.as_str().or_else(|| u.get("url").and_then(Value::as_str))
                            })
                            .or_else(|| obj.get("image").and_then(Value::as_str))
                            .or_else(|| obj.get("url").and_then(Value::as_str))
                            .ok_or_else(|| Error::new_bad_request("image part missing data URL"))?;
                        parts.push(ContentPart::Image(decode_image_url(url)?));
                    }
                    "video" | "video_url" | "input_video" => {
                        let vfield = obj.get("video_url").or_else(|| obj.get("video"));
                        let url = vfield
                            .and_then(|u| {
                                u.as_str().or_else(|| u.get("url").and_then(Value::as_str))
                            })
                            .or_else(|| obj.get("url").and_then(Value::as_str))
                            .ok_or_else(|| Error::new_bad_request("video part missing data URL"))?;
                        let sub = vfield.and_then(Value::as_object);
                        let fps = sub
                            .map(|m| read_positive_i32(m, "fps", Q4_VIDEO_DEFAULT_FPS))
                            .unwrap_or_else(|| read_positive_i32(obj, "fps", Q4_VIDEO_DEFAULT_FPS));
                        let max_frames = sub
                            .map(|m| {
                                read_positive_i32(m, "max_frames", Q4_VIDEO_DEFAULT_MAX_FRAMES)
                            })
                            .unwrap_or_else(|| {
                                read_positive_i32(obj, "max_frames", Q4_VIDEO_DEFAULT_MAX_FRAMES)
                            });
                        parts.push(ContentPart::Video(decode_video_url(url, fps, max_frames)?));
                    }
                    "audio" | "audio_url" | "input_audio" => {
                        return Err(Error::new_bad_request(
                            "Qwen4-35B-A3B does not support audio input parts",
                        ));
                    }
                    other => {
                        return Err(Error::new_bad_request(format!(
                            "unsupported content part type: {other:?}"
                        )));
                    }
                }
            }
            Ok(parts)
        }
        other => Ok(vec![ContentPart::Text(json_value_as_text(other))]),
    }
}

/// Normalizes strict tool-call arguments (JSON string, object, or list of objects) to ordered pairs.
fn normalize_tool_arguments(raw: Option<&Value>) -> Result<Vec<(String, String)>, Error> {
    let Some(v) = raw else {
        return Ok(Vec::new());
    };
    let parsed_owned: Value;
    let target = match v {
        Value::Null => return Ok(Vec::new()),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            parsed_owned = serde_json::from_str(trimmed).map_err(|_| {
                Error::new_bad_request(format!("tool arguments not valid JSON: {s:?}"))
            })?;
            &parsed_owned
        }
        other => other,
    };
    match target {
        Value::Object(map) => Ok(map
            .iter()
            .map(|(k, val)| (k.clone(), json_value_as_text(val)))
            .collect()),
        Value::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                let Some(map) = item.as_object() else {
                    return Err(Error::new_bad_request(
                        "tool argument array entries must be JSON objects",
                    ));
                };
                for (k, val) in map {
                    pairs.push((k.clone(), json_value_as_text(val)));
                }
            }
            Ok(pairs)
        }
        _ => Err(Error::new_bad_request(
            "tool arguments must decode to a JSON object or array of objects",
        )),
    }
}

/// Reorders each consecutive run of `Role::Tool` messages to match the preceding assistant's
/// `tool_calls[].id` order when every message in the run resolves cleanly.
fn reorder_tool_results(messages: Vec<Message>) -> Vec<Message> {
    let mut out = Vec::with_capacity(messages.len());
    let mut id_pos: HashMap<String, usize> = HashMap::new();
    let mut iter = messages.into_iter().peekable();
    while let Some(msg) = iter.next() {
        if msg.role == Role::Assistant {
            id_pos.clear();
            for (idx, tc) in msg.tool_calls.iter().enumerate() {
                if let Some(ref cid) = tc.id {
                    id_pos.entry(cid.clone()).or_insert(idx + 1);
                }
            }
            out.push(msg);
            continue;
        }
        if msg.role != Role::Tool {
            out.push(msg);
            continue;
        }
        let mut run = vec![msg];
        while iter.peek().is_some_and(|m| m.role == Role::Tool) {
            run.push(iter.next().expect("peeked tool"));
        }
        let positions: Option<Vec<usize>> = run
            .iter()
            .map(|tm| {
                tm.tool_call_id
                    .as_deref()
                    .and_then(|cid| id_pos.get(cid).copied())
            })
            .collect();
        if let Some(keys) = positions {
            let mut keyed: Vec<(usize, usize, Message)> = run
                .into_iter()
                .enumerate()
                .map(|(off, m)| (keys[off], off, m))
                .collect();
            keyed.sort_by_key(|&(pos, off, _)| (pos, off));
            out.extend(keyed.into_iter().map(|(_, _, m)| m));
        } else {
            out.extend(run);
        }
    }
    out
}

/// Strips `reasoning_content` from assistant turns strictly before the final `Role::User` message.
fn strip_reasoning_before_last_user(messages: &mut [Message]) {
    let Some(last_user) = messages.iter().rposition(|m| m.role == Role::User) else {
        return;
    };
    for msg in &mut messages[..last_user] {
        if msg.role == Role::Assistant {
            msg.reasoning_content.clear();
        }
    }
}

/// Normalizes Chat Completions tool definitions into `{"type": "function", "function": ...}`.
fn parse_chat_tools(raw: Option<&Value>) -> Result<Vec<Value>, Error> {
    let Some(v) = raw else {
        return Ok(Vec::new());
    };
    if v.is_null() {
        return Ok(Vec::new());
    }
    let Some(items) = v.as_array() else {
        return Err(Error::new_bad_request("tools must be an array"));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(obj) = item.as_object() else {
            return Err(Error::new_bad_request("each tool entry must be an object"));
        };
        if obj.get("type").and_then(Value::as_str) == Some("function")
            && obj.contains_key("function")
        {
            out.push(item.clone());
        } else if let Some(func) = obj.get("function") {
            out.push(json!({"type": "function", "function": func}));
        } else {
            out.push(json!({"type": "function", "function": item}));
        }
    }
    Ok(out)
}

/// Normalizes Responses API tool declarations, tracking custom and namespaced tools.
fn parse_responses_tools(
    raw: Option<&Value>,
) -> Result<(Vec<Value>, usize, ResponsesToolMeta), Error> {
    let Some(v) = raw else {
        return Ok((Vec::new(), 0, ResponsesToolMeta::default()));
    };
    if v.is_null() {
        return Ok((Vec::new(), 0, ResponsesToolMeta::default()));
    }
    let Some(items) = v.as_array() else {
        return Err(Error::new_bad_request("tools must be an array"));
    };
    let mut out = Vec::new();
    let mut dropped = 0usize;
    let mut meta = ResponsesToolMeta::default();
    for item in items {
        let Some(obj) = item.as_object() else {
            return Err(Error::new_bad_request("each tool entry must be an object"));
        };
        match obj.get("type").and_then(Value::as_str) {
            Some("function") => {
                if let Some(func) = obj.get("function") {
                    out.push(json!({"type": "function", "function": func}));
                } else {
                    let Some(name) = obj.get("name").and_then(Value::as_str) else {
                        return Err(Error::new_bad_request("function tool missing name"));
                    };
                    let mut fn_obj = Map::new();
                    fn_obj.insert("name".into(), Value::String(name.to_string()));
                    if let Some(desc) = obj.get("description") {
                        fn_obj.insert("description".into(), desc.clone());
                    }
                    if let Some(params) = obj.get("parameters") {
                        fn_obj.insert("parameters".into(), params.clone());
                    }
                    out.push(json!({"type": "function", "function": Value::Object(fn_obj)}));
                }
            }
            Some("custom") => {
                let Some(name) = obj.get("name").and_then(Value::as_str) else {
                    return Err(Error::new_bad_request("custom tool missing name"));
                };
                let desc = obj.get("description").and_then(Value::as_str).unwrap_or("");
                meta.custom_tools.insert(name.to_string());
                out.push(json!({
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "input": {"type": "string", "description": "Tool input text"}
                            },
                            "required": ["input"]
                        }
                    }
                }));
            }
            Some("namespace") => {
                let Some(ns) = obj.get("name").and_then(Value::as_str) else {
                    dropped += 1;
                    continue;
                };
                let Some(sub_tools) = obj.get("tools").and_then(Value::as_array) else {
                    dropped += 1;
                    continue;
                };
                for sub in sub_tools {
                    let Some(so) = sub.as_object() else {
                        dropped += 1;
                        continue;
                    };
                    let Some(bare) = so.get("name").and_then(Value::as_str) else {
                        dropped += 1;
                        continue;
                    };
                    let full = format!("{ns}{NAMESPACE_SEP}{bare}");
                    meta.namespaced_tools
                        .insert(full.clone(), (ns.to_string(), bare.to_string()));
                    let mut fn_obj = Map::new();
                    fn_obj.insert("name".into(), Value::String(full));
                    if let Some(desc) = so.get("description") {
                        fn_obj.insert("description".into(), desc.clone());
                    }
                    if let Some(params) = so.get("parameters") {
                        fn_obj.insert("parameters".into(), params.clone());
                    }
                    out.push(json!({"type": "function", "function": Value::Object(fn_obj)}));
                }
            }
            _ => dropped += 1,
        }
    }
    Ok((out, dropped, meta))
}

/// Parses one Chat Completions `messages` JSON array into normalized `Message` items.
fn parse_chat_messages(raw: Option<&Value>) -> Result<Vec<Message>, Error> {
    let Some(items) = raw.and_then(Value::as_array) else {
        return Err(Error::new_bad_request("messages must be a JSON array"));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(obj) = item.as_object() else {
            return Err(Error::new_bad_request("each message must be an object"));
        };
        let role_str = obj
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::new_bad_request("message missing string role"))?;
        let role = match role_str {
            "system" | "developer" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            other => {
                return Err(Error::new_bad_request(format!(
                    "unsupported message role: {other:?}"
                )));
            }
        };
        let reasoning_content = reasoning_value_to_text(
            obj.get("reasoning_content")
                .or_else(|| obj.get("reasoning")),
        );
        let parts = parse_content_parts(obj.get("content"))?;
        let tool_call_id =
            obj.get("tool_call_id")
                .or_else(|| obj.get("id"))
                .and_then(|v| match v {
                    Value::Null => None,
                    Value::String(s) => Some(s.clone()),
                    other => Some(other.to_string()),
                });
        let mut tool_calls = Vec::new();
        if let Some(tcs) = obj.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                let Some(tco) = tc.as_object() else {
                    return Err(Error::new_bad_request("each tool_call must be an object"));
                };
                let id = tco.get("id").and_then(|v| match v {
                    Value::Null => None,
                    Value::String(s) => Some(s.clone()),
                    other => Some(other.to_string()),
                });
                let (name, args_val) =
                    if let Some(fn_obj) = tco.get("function").and_then(Value::as_object) {
                        (
                            fn_obj
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                            fn_obj.get("arguments"),
                        )
                    } else {
                        (
                            tco.get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string(),
                            tco.get("arguments"),
                        )
                    };
                let params = normalize_tool_arguments(args_val)?;
                tool_calls.push(ToolCallInput { id, name, params });
            }
        }
        out.push(Message {
            role,
            tool_call_id,
            reasoning_content,
            parts,
            tool_calls,
        });
    }
    Ok(out)
}

/// Parses OpenAI Responses API `instructions` and `input` into normalized `Message` items.
fn parse_responses_messages(root: &Map<String, Value>) -> Result<(Vec<Message>, usize), Error> {
    let mut out = Vec::new();
    if let Some(instr) = root.get("instructions").and_then(Value::as_str)
        && !instr.is_empty()
    {
        out.push(Message {
            role: Role::System,
            tool_call_id: None,
            reasoning_content: String::new(),
            parts: vec![ContentPart::Text(instr.to_string())],
            tool_calls: Vec::new(),
        });
    }
    let Some(input) = root.get("input") else {
        return Err(Error::new_bad_request("missing input field"));
    };
    if let Some(text) = input.as_str() {
        out.push(Message {
            role: Role::User,
            tool_call_id: None,
            reasoning_content: String::new(),
            parts: vec![ContentPart::Text(text.to_string())],
            tool_calls: Vec::new(),
        });
        return Ok((out, 1));
    }
    let Some(items) = input.as_array() else {
        return Err(Error::new_bad_request("input must be a string or array"));
    };
    let count = items.len();
    let mut pending_reasoning = String::new();
    for item in items {
        let Some(obj) = item.as_object() else {
            return Err(Error::new_bad_request(
                "input array entries must be objects",
            ));
        };
        let itype = obj.get("type").and_then(Value::as_str);
        match itype {
            Some("reasoning") => {
                let text =
                    reasoning_value_to_text(obj.get("content").or_else(|| obj.get("summary")));
                if !text.is_empty() {
                    pending_reasoning.push_str(&text);
                }
            }
            Some("function_call") => {
                let bare = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::new_bad_request("function_call missing name"))?;
                let name = match obj.get("namespace").and_then(Value::as_str) {
                    Some(ns) if !ns.is_empty() => format!("{ns}{NAMESPACE_SEP}{bare}"),
                    _ => bare.to_string(),
                };
                let call_id = obj
                    .get("call_id")
                    .or_else(|| obj.get("id"))
                    .and_then(Value::as_str)
                    .map(String::from);
                let params = normalize_tool_arguments(obj.get("arguments"))?;
                let tc = ToolCallInput {
                    id: call_id,
                    name,
                    params,
                };
                if let Some(last) = out.last_mut()
                    && last.role == Role::Assistant
                    && pending_reasoning.is_empty()
                {
                    last.tool_calls.push(tc);
                } else {
                    out.push(Message {
                        role: Role::Assistant,
                        tool_call_id: None,
                        reasoning_content: std::mem::take(&mut pending_reasoning),
                        parts: Vec::new(),
                        tool_calls: vec![tc],
                    });
                }
            }
            Some("custom_tool_call") => {
                let name = obj
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::new_bad_request("custom_tool_call missing name"))?
                    .to_string();
                let call_id = obj
                    .get("call_id")
                    .or_else(|| obj.get("id"))
                    .and_then(Value::as_str)
                    .map(String::from);
                let input_text = obj
                    .get("input")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let tc = ToolCallInput {
                    id: call_id,
                    name,
                    params: vec![("input".to_string(), input_text)],
                };
                if let Some(last) = out.last_mut()
                    && last.role == Role::Assistant
                    && pending_reasoning.is_empty()
                {
                    last.tool_calls.push(tc);
                } else {
                    out.push(Message {
                        role: Role::Assistant,
                        tool_call_id: None,
                        reasoning_content: std::mem::take(&mut pending_reasoning),
                        parts: Vec::new(),
                        tool_calls: vec![tc],
                    });
                }
            }
            Some("function_call_output" | "custom_tool_call_output") => {
                let call_id = obj.get("call_id").and_then(Value::as_str).map(String::from);
                let parts = parse_content_parts(obj.get("output"))?;
                out.push(Message {
                    role: Role::Tool,
                    tool_call_id: call_id,
                    reasoning_content: String::new(),
                    parts,
                    tool_calls: Vec::new(),
                });
            }
            None | Some("message") => {
                let role_str = obj
                    .get("role")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::new_bad_request("message item missing role"))?;
                let role = match role_str {
                    "system" | "developer" => Role::System,
                    "user" => Role::User,
                    "assistant" => Role::Assistant,
                    "tool" => Role::Tool,
                    other => {
                        return Err(Error::new_bad_request(format!(
                            "unsupported message role: {other:?}"
                        )));
                    }
                };
                let parts = parse_content_parts(obj.get("content"))?;
                let reasoning_content = if role == Role::Assistant {
                    let mut r = std::mem::take(&mut pending_reasoning);
                    let extra = reasoning_value_to_text(
                        obj.get("reasoning_content")
                            .or_else(|| obj.get("reasoning")),
                    );
                    r.push_str(&extra);
                    r
                } else {
                    String::new()
                };
                out.push(Message {
                    role,
                    tool_call_id: None,
                    reasoning_content,
                    parts,
                    tool_calls: Vec::new(),
                });
            }
            Some(other) => {
                return Err(Error::new_bad_request(format!(
                    "unsupported Responses input item type: {other:?}"
                )));
            }
        }
    }
    if !pending_reasoning.is_empty() {
        out.push(Message {
            role: Role::Assistant,
            tool_call_id: None,
            reasoning_content: pending_reasoning,
            parts: Vec::new(),
            tool_calls: Vec::new(),
        });
    }
    Ok((out, count))
}

/// Appends a scaffolding segment recognizing added control tokens.
fn push_sp(segs: &mut Vec<RenderSegment>, text: impl Into<String>) {
    let text = text.into();
    if !text.is_empty() {
        segs.push(RenderSegment {
            text,
            allow_special: true,
        });
    }
}

/// Appends a plain-data segment where special-token spellings are never recognized.
fn push_dt(segs: &mut Vec<RenderSegment>, text: impl Into<String>) {
    let text = text.into();
    if !text.is_empty() {
        segs.push(RenderSegment {
            text,
            allow_special: false,
        });
    }
}

/// Appends `parts` as data/media segments and collects corresponding visual payloads in `media`.
fn render_parts(parts: &[ContentPart], segs: &mut Vec<RenderSegment>, media: &mut Vec<Vec<u8>>) {
    for part in parts {
        match part {
            ContentPart::Text(t) => push_dt(segs, t.clone()),
            ContentPart::Image(bytes) => {
                push_sp(
                    segs,
                    format!("{TOKEN_VISION_START}{IMAGE_TOKEN}{TOKEN_VISION_END}"),
                );
                media.push(bytes.clone());
            }
            ContentPart::Video(blocks) => {
                for (pkt, ts) in blocks {
                    push_dt(segs, format!("<{ts:.1} seconds>"));
                    push_sp(
                        segs,
                        format!("{TOKEN_VISION_START}{IMAGE_TOKEN}{TOKEN_VISION_END}"),
                    );
                    media.push(pkt.clone());
                }
            }
        }
    }
}

/// Renders the exact `# Tools` / `<tools>...</tools>` section matching `encoding_qwen4.py`.
fn render_tools_block(segs: &mut Vec<RenderSegment>, tools: &[Value]) {
    push_sp(
        segs,
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
    );
    for tool in tools {
        push_dt(segs, serde_json::to_string(tool).unwrap_or_default());
        push_sp(segs, "\n");
    }
    push_sp(
        segs,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
    );
    push_sp(segs, format!("{TOKEN_TOOL_OPEN}\n"));
    push_dt(
        segs,
        "<function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n",
    );
    push_sp(segs, TOKEN_TOOL_CLOSE);
}

/// Renders normalized `messages` and `tools` into `(segments, media)` matching `encoding_qwen4.py`.
fn render_conversation(
    mut messages: Vec<Message>,
    tools: &[Value],
    effort: ReasoningEffort,
    preserve_thinking: bool,
) -> (Vec<RenderSegment>, Vec<Vec<u8>>) {
    if !preserve_thinking {
        strip_reasoning_before_last_user(&mut messages);
    }
    let mut messages = reorder_tool_results(messages);

    // Prepend synthetic leading system message carrying the active reasoning effort.
    messages.insert(
        0,
        Message {
            role: Role::System,
            tool_call_id: None,
            reasoning_content: String::new(),
            parts: vec![ContentPart::Text(format!(
                "Reasoning effort is set to {}.",
                effort.as_str()
            ))],
            tool_calls: Vec::new(),
        },
    );

    let mut segs = Vec::new();
    let mut media = Vec::new();
    for (idx, msg) in messages.iter().enumerate() {
        match msg.role {
            Role::System => {
                push_sp(&mut segs, format!("{TOKEN_IM_START}system\n"));
                let mut content_segs = Vec::new();
                render_parts(&msg.parts, &mut content_segs, &mut media);
                let has_text = content_segs.iter().any(|s| !s.text.is_empty());
                segs.extend(content_segs);
                if idx == 0 && !tools.is_empty() {
                    if has_text {
                        push_sp(&mut segs, "\n\n");
                    }
                    render_tools_block(&mut segs, tools);
                }
                push_sp(&mut segs, format!("{TOKEN_IM_END}\n"));
            }
            Role::User => {
                push_sp(&mut segs, format!("{TOKEN_IM_START}user\n"));
                render_parts(&msg.parts, &mut segs, &mut media);
                push_sp(&mut segs, format!("{TOKEN_IM_END}\n"));
            }
            Role::Tool => {
                push_sp(&mut segs, format!("{TOKEN_IM_START}tool\n"));
                render_parts(&msg.parts, &mut segs, &mut media);
                push_sp(&mut segs, format!("\n{TOKEN_IM_END}\n"));
            }
            Role::Assistant => {
                push_sp(&mut segs, format!("{TOKEN_IM_START}assistant\n"));
                let mut content_block = Vec::new();
                render_parts(&msg.parts, &mut content_block, &mut media);
                for seg in &mut content_block {
                    if seg.text.is_empty() {
                        continue;
                    }
                    if seg.allow_special {
                        break;
                    }
                    seg.text = seg.text.trim_start().to_string();
                    if !seg.text.is_empty() {
                        break;
                    }
                }
                for seg in content_block.iter_mut().rev() {
                    if seg.text.is_empty() {
                        continue;
                    }
                    if seg.allow_special {
                        break;
                    }
                    seg.text = seg.text.trim_end().to_string();
                    if !seg.text.is_empty() {
                        break;
                    }
                }
                let reasoning = msg.reasoning_content.trim();
                push_sp(&mut segs, TOKEN_THINK_OPEN);
                push_dt(&mut segs, reasoning);
                push_sp(&mut segs, TOKEN_THINK_CLOSE);
                for seg in content_block {
                    if !seg.text.is_empty() {
                        segs.push(seg);
                    }
                }
                for tc in &msg.tool_calls {
                    // Keep the entire inner XML-ish call body in one data segment for BPE parity.
                    let mut body = String::new();
                    body.push_str(FN_OPEN_PREFIX);
                    body.push_str(&tc.name);
                    body.push_str(">\n");
                    for (k, v) in &tc.params {
                        body.push_str(PARAM_OPEN_PREFIX);
                        body.push_str(k);
                        body.push_str(">\n");
                        body.push_str(v);
                        body.push_str("\n</parameter>\n");
                    }
                    body.push_str("</function>\n");
                    push_sp(&mut segs, format!("{TOKEN_TOOL_OPEN}\n"));
                    push_dt(&mut segs, body);
                    push_sp(&mut segs, TOKEN_TOOL_CLOSE);
                }
                push_sp(&mut segs, TOKEN_IM_END);
                push_sp(&mut segs, "\n");
            }
        }
    }

    // Generation prompt: `<|im_start|>assistant\n<think>` plus `</think>` when off.
    push_sp(&mut segs, format!("{TOKEN_IM_START}assistant\n"));
    push_sp(&mut segs, TOKEN_THINK_OPEN);
    if effort.is_off() {
        push_sp(&mut segs, TOKEN_THINK_CLOSE);
    }
    (segs, media)
}

/// Flattens `RenderSegment` chunks into `(prompt_bytes, special_ranges)` for `tokenize_spans`.
fn flatten_segments(segs: &[RenderSegment]) -> (Vec<u8>, Vec<Range<usize>>) {
    let total_len: usize = segs.iter().map(|s| s.text.len()).sum();
    let mut bytes = Vec::with_capacity(total_len);
    let mut special_ranges = Vec::new();
    for seg in segs {
        let start = bytes.len();
        bytes.extend_from_slice(seg.text.as_bytes());
        let end = bytes.len();
        if seg.allow_special && end > start {
            special_ranges.push(start..end);
        }
    }
    (bytes, special_ranges)
}

/// Validates, renders, and tokenizes a Chat Completions or Responses API HTTP body for Qwen4.
pub fn prepare_request(
    body: &[u8],
    defaults: &Defaults,
    tokenizer: engine::Tokenizer,
    api: Api,
) -> Result<PreparedRequest, Error> {
    let parsed: Value = serde_json::from_slice(body)
        .map_err(|err| Error::new_bad_request(format!("invalid JSON body: {err}")))?;
    let Some(root) = parsed.as_object() else {
        return Err(Error::new_bad_request("request body must be a JSON object"));
    };

    let model_id = root
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&defaults.model_id)
        .to_string();
    let is_streamed = match root.get("stream") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(Error::new_bad_request("stream must be a boolean")),
    };
    let include_usage = root
        .get("stream_options")
        .and_then(Value::as_object)
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let template_kwargs = match root.get("chat_template_kwargs") {
        None | Some(Value::Null) => None,
        Some(Value::Object(map)) => Some(map),
        Some(_) => {
            return Err(Error::new_bad_request(
                "chat_template_kwargs must be a JSON object",
            ));
        }
    };
    let enable_thinking = read_optional_bool(root, template_kwargs, "enable_thinking")?;
    let preserve_thinking =
        read_optional_bool(root, template_kwargs, "preserve_thinking")?.unwrap_or(true);

    let raw_effort_val = match api {
        Api::ChatCompletions => root
            .get("reasoning_effort")
            .or_else(|| template_kwargs.and_then(|kw| kw.get("reasoning_effort"))),
        Api::Responses => root
            .get("reasoning")
            .and_then(Value::as_object)
            .and_then(|r| r.get("effort"))
            .or_else(|| root.get("reasoning_effort"))
            .or_else(|| template_kwargs.and_then(|kw| kw.get("reasoning_effort"))),
    };
    let requested_effort = match raw_effort_val {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(ReasoningEffort::parse(s, api == Api::Responses)?),
        Some(_) => {
            return Err(Error::new_bad_request(
                "reasoning_effort must be a string or null",
            ));
        }
    };
    let effort = normalize_thinking_controls(enable_thinking, requested_effort, defaults.effort)?;
    let sampling = read_sampling(root, effort.default_sampling())?;
    let max_tokens = match api {
        Api::ChatCompletions => read_token_limit(root, DEFAULT_MAX_TOKENS)?,
        Api::Responses => match root.get("max_output_tokens") {
            None | Some(Value::Null) => DEFAULT_MAX_TOKENS,
            Some(v) => v.as_i64().filter(|&n| n > 0).ok_or_else(|| {
                Error::new_bad_request("max_output_tokens must be a positive integer")
            })?,
        },
    };
    let stop = read_stop_sequences(root)?;

    let (messages, message_count, tools, dropped_tool_count, tool_meta) = match api {
        Api::ChatCompletions => {
            let msgs = parse_chat_messages(root.get("messages"))?;
            let count = msgs.len();
            let tools = parse_chat_tools(root.get("tools"))?;
            (msgs, count, tools, 0usize, ResponsesToolMeta::default())
        }
        Api::Responses => {
            let (msgs, count) = parse_responses_messages(root)?;
            let (tools, dropped, meta) = parse_responses_tools(root.get("tools"))?;
            (msgs, count, tools, dropped, meta)
        }
    };
    let tool_count = tools.len();
    let (segs, media) = render_conversation(messages, &tools, effort, preserve_thinking);
    let (prompt_bytes, special_ranges) = flatten_segments(&segs);
    let prompt = tokenizer.tokenize_spans(&prompt_bytes, &special_ranges);

    Ok(PreparedRequest {
        api,
        model_id,
        is_streamed,
        include_usage,
        stop,
        effort,
        sampling,
        max_tokens,
        tokenizer,
        prompt,
        media,
        message_count,
        tool_count,
        dropped_tool_count,
        tool_meta,
    })
}

// ---- XML-ish tool-call parser and move-consuming TokenStateMachine ----

/// Strips one leading `\n` or `\r\n` from `s`.
fn strip_leading_newline(s: &str) -> Option<&str> {
    s.strip_prefix("\r\n").or_else(|| s.strip_prefix('\n'))
}

/// Strips one trailing `\n` or `\r\n` from `s`.
fn strip_trailing_newline(s: &str) -> Option<&str> {
    s.strip_suffix("\r\n").or_else(|| s.strip_suffix('\n'))
}

/// Parses Qwen4's inner `<tool_call>` XML-ish markup into `(function_name, arguments_object)`.
fn parse_qwen4_tool_call(raw: &str) -> Option<(String, Map<String, Value>)> {
    let rest = strip_leading_newline(raw)?;
    let after_fn = rest.strip_prefix(FN_OPEN_PREFIX)?;
    let gt = after_fn.find('>')?;
    let name = after_fn[..gt].to_string();
    let after_gt = strip_leading_newline(&after_fn[gt + 1..])?;
    let before_trail = strip_trailing_newline(after_gt)?;
    let body = before_trail.strip_suffix(FN_CLOSE_TAG)?;

    let mut args = Map::new();
    let mut cursor = body;
    while !cursor.is_empty() {
        let Some(p_start) = cursor.find(PARAM_OPEN_PREFIX) else {
            break;
        };
        let after_p = &cursor[p_start + PARAM_OPEN_PREFIX.len()..];
        let Some(p_gt) = after_p.find('>') else {
            break;
        };
        let key = after_p[..p_gt].to_string();
        let Some(val_start) = strip_leading_newline(&after_p[p_gt + 1..]) else {
            break;
        };
        let close_pos = val_start
            .find(&format!("\r\n{PARAM_CLOSE_TAG}"))
            .map(|p| (p, 2 + PARAM_CLOSE_TAG.len()))
            .or_else(|| {
                val_start
                    .find(&format!("\n{PARAM_CLOSE_TAG}"))
                    .map(|p| (p, 1 + PARAM_CLOSE_TAG.len()))
            })?;
        let val_str = &val_start[..close_pos.0];
        let parsed = serde_json::from_str::<Value>(val_str)
            .unwrap_or_else(|_| Value::String(val_str.to_string()));
        args.insert(key, parsed);
        cursor = &val_start[close_pos.0 + close_pos.1..];
    }
    Some((name, args))
}

/// Incremental UTF-8 decoder buffering incomplete multi-byte sequences across token boundaries.
#[derive(Default)]
struct Utf8Buffer {
    /// Pending trailing bytes from an unfinished UTF-8 code point.
    pending: Vec<u8>,
}

impl Utf8Buffer {
    /// Appends `bytes` and returns all complete UTF-8 text decoded so far.
    fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        // SAFETY: `from_utf8` verified `..valid_up_to` is valid UTF-8.
                        out.push_str(unsafe {
                            std::str::from_utf8_unchecked(&self.pending[..valid_up_to])
                        });
                    }
                    if let Some(bad_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..valid_up_to + bad_len);
                    } else {
                        self.pending.drain(..valid_up_to);
                        break;
                    }
                }
            }
        }
        out
    }

    /// Flushes any remaining incomplete bytes as replacement characters at end of stream.
    fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

/// Resolved special control token identifiers for Qwen4 streaming output parsing.
#[derive(Clone, Copy, Debug)]
struct SpecialIds {
    /// Token id for `</think>`.
    think_close: Option<i32>,
    /// Token id for `<tool_call>`.
    tool_open: Option<i32>,
    /// Token id for `</tool_call>`.
    tool_close: Option<i32>,
    /// Token id for `<|im_end|>`.
    im_end: Option<i32>,
    /// Token id for `<|endoftext|>`.
    endoftext: Option<i32>,
}

impl SpecialIds {
    /// Looks up Qwen4 control token IDs from `tokenizer`.
    fn from_tokenizer(tokenizer: engine::Tokenizer) -> Self {
        Self {
            think_close: tokenizer.find_added_token(TOKEN_THINK_CLOSE),
            tool_open: tokenizer.find_added_token(TOKEN_TOOL_OPEN),
            tool_close: tokenizer.find_added_token(TOKEN_TOOL_CLOSE),
            im_end: tokenizer.find_added_token(TOKEN_IM_END),
            endoftext: tokenizer.find_added_token(TOKEN_ENDOFTEXT),
        }
    }
}

/// High-level semantic events emitted by `Qwen4ParserMachine`.
#[derive(Clone, Debug, PartialEq)]
enum ParsedEvent {
    /// Begins an assistant reasoning item.
    ThinkingStart,
    /// Appends decoded UTF-8 reasoning text.
    ThinkingDelta(String),
    /// Ends the active assistant reasoning item.
    ThinkingEnd,
    /// Begins an assistant visible text item.
    TextStart,
    /// Appends decoded UTF-8 visible text.
    TextDelta(String),
    /// Ends the active assistant visible text item.
    TextEnd,
    /// Emits one completed XML-ish tool invocation converted to JSON arguments.
    ToolCall {
        /// Generated unique call identifier (`call_...`).
        call_id: String,
        /// Function name (possibly `namespace::name` for Responses API).
        name: String,
        /// Serialized JSON argument object string.
        arguments: String,
        /// Parsed JSON argument object value.
        args_value: Value,
    },
}

/// Typestate representing the active output region of a Qwen4 assistant turn.
#[derive(Debug)]
enum BlockState {
    /// Inside the prefilled `<think>` region prior to `</think>`.
    Thinking {
        /// True after `ThinkingStart` has been emitted for non-empty reasoning.
        opened: bool,
    },
    /// Inside visible assistant text outside `<think>` and `<tool_call>`.
    Text {
        /// True after `TextStart` has been emitted for non-empty text.
        opened: bool,
    },
    /// Inside an active `<tool_call>...</tool_call>` block accumulating raw UTF-8 bytes.
    ToolCall {
        /// Accumulated token bytes inside `<tool_call>` before `</tool_call>`.
        body_bytes: Vec<u8>,
    },
    /// Terminal stopped state after `<|im_end|>`, `<|endoftext|>`, or a stop sequence.
    Stopped,
}

/// Move-consuming token state machine parsing Qwen4 assistant responses.
struct Qwen4ParserMachine {
    /// Control token IDs driving state transitions.
    ids: SpecialIds,
    /// Incremental UTF-8 decoder shared across text and reasoning tokens.
    utf8: Utf8Buffer,
    /// Non-empty client stop sequences matched against visible text.
    stops: Vec<String>,
    /// Length in bytes of the longest client stop sequence.
    max_stop_bytes: usize,
    /// Trailing visible text held back to detect split stop sequences.
    stop_holdback: String,
    /// True once a client stop sequence ended generation.
    stopped_by_sequence: bool,
    /// Count of tokens produced inside the reasoning region.
    reasoning_tokens: usize,
}

impl Qwen4ParserMachine {
    /// Appends visible text `chunk` with stop-sequence holdback; returns true when stopped.
    fn push_text(&mut self, opened: &mut bool, chunk: &str, out: &mut Vec<ParsedEvent>) -> bool {
        if chunk.is_empty() {
            return false;
        }
        if self.stops.is_empty() {
            if !*opened {
                out.push(ParsedEvent::TextStart);
                *opened = true;
            }
            out.push(ParsedEvent::TextDelta(chunk.to_string()));
            return false;
        }
        self.stop_holdback.push_str(chunk);
        let earliest = self
            .stops
            .iter()
            .filter_map(|stop| self.stop_holdback.find(stop.as_str()))
            .min();
        if let Some(pos) = earliest {
            let prefix = self.stop_holdback[..pos].to_string();
            self.stop_holdback.clear();
            if !prefix.is_empty() {
                if !*opened {
                    out.push(ParsedEvent::TextStart);
                    *opened = true;
                }
                out.push(ParsedEvent::TextDelta(prefix));
            }
            if *opened {
                out.push(ParsedEvent::TextEnd);
                *opened = false;
            }
            self.stopped_by_sequence = true;
            return true;
        }
        let keep = self.max_stop_bytes.saturating_sub(1);
        if self.stop_holdback.len() > keep {
            let mut flush_to = self.stop_holdback.len() - keep;
            while flush_to > 0 && !self.stop_holdback.is_char_boundary(flush_to) {
                flush_to -= 1;
            }
            if flush_to > 0 {
                let emit = self.stop_holdback[..flush_to].to_string();
                self.stop_holdback.drain(..flush_to);
                if !*opened {
                    out.push(ParsedEvent::TextStart);
                    *opened = true;
                }
                out.push(ParsedEvent::TextDelta(emit));
            }
        }
        false
    }

    /// Flushes UTF-8 and stop holdback and closes visible text when open; returns true if stopped.
    fn close_text(&mut self, mut opened: bool, out: &mut Vec<ParsedEvent>) -> bool {
        let tail = self.utf8.flush();
        if self.push_text(&mut opened, &tail, out) {
            return true;
        }
        if !self.stop_holdback.is_empty() {
            let rem = std::mem::take(&mut self.stop_holdback);
            if !opened {
                out.push(ParsedEvent::TextStart);
                opened = true;
            }
            out.push(ParsedEvent::TextDelta(rem));
        }
        if opened {
            out.push(ParsedEvent::TextEnd);
        }
        false
    }

    /// Flushes pending UTF-8 bytes and closes the active reasoning block when opened.
    fn close_thinking(&mut self, mut opened: bool, out: &mut Vec<ParsedEvent>) {
        let tail = self.utf8.flush();
        if !tail.is_empty() {
            if !opened {
                out.push(ParsedEvent::ThinkingStart);
                opened = true;
            }
            out.push(ParsedEvent::ThinkingDelta(tail));
        }
        if opened {
            out.push(ParsedEvent::ThinkingEnd);
        }
    }

    /// Emits a parsed tool call, falling back to plain text only when XML-ish markup is malformed.
    fn emit_tool_call(&mut self, body_bytes: Vec<u8>, out: &mut Vec<ParsedEvent>) {
        let raw = String::from_utf8_lossy(&body_bytes);
        if let Some((name, args_map)) = parse_qwen4_tool_call(&raw) {
            let args_value = Value::Object(args_map);
            let arguments = serde_json::to_string(&args_value).unwrap_or_else(|_| "{}".into());
            out.push(ParsedEvent::ToolCall {
                call_id: generate_random_id("call_"),
                name,
                arguments,
                args_value,
            });
        } else if !raw.is_empty() {
            let mut opened = false;
            if !self.push_text(&mut opened, &raw, out) {
                let _ = self.close_text(opened, out);
            }
        }
    }
}

impl TokenStateMachine for Qwen4ParserMachine {
    type State = BlockState;
    type Event = ParsedEvent;

    fn step(
        &mut self,
        state: BlockState,
        token: TokenId,
        bytes: &[u8],
        out: &mut Vec<ParsedEvent>,
    ) -> BlockState {
        let tid = token.0;
        if matches!(state, BlockState::Stopped) {
            return BlockState::Stopped;
        }
        if Some(tid) == self.ids.im_end || Some(tid) == self.ids.endoftext {
            self.finish(state, out);
            return BlockState::Stopped;
        }
        match state {
            BlockState::Thinking { mut opened } => {
                if Some(tid) == self.ids.think_close {
                    self.close_thinking(opened, out);
                    return BlockState::Text { opened: false };
                }
                // Stray `</tool_call>` inside `<think>` never corrupts parser state.
                if Some(tid) == self.ids.tool_close {
                    return BlockState::Thinking { opened };
                }
                self.reasoning_tokens += 1;
                let text = self.utf8.push(bytes);
                if !text.is_empty() {
                    if !opened {
                        out.push(ParsedEvent::ThinkingStart);
                        opened = true;
                    }
                    out.push(ParsedEvent::ThinkingDelta(text));
                }
                BlockState::Thinking { opened }
            }
            BlockState::Text { mut opened } => {
                if Some(tid) == self.ids.tool_open {
                    return if self.close_text(opened, out) {
                        BlockState::Stopped
                    } else {
                        BlockState::ToolCall {
                            body_bytes: Vec::new(),
                        }
                    };
                }
                // Stray `</tool_call>` or `</think>` outside an active block is ignored cleanly.
                if Some(tid) == self.ids.tool_close || Some(tid) == self.ids.think_close {
                    return BlockState::Text { opened };
                }
                let text = self.utf8.push(bytes);
                if self.push_text(&mut opened, &text, out) {
                    BlockState::Stopped
                } else {
                    BlockState::Text { opened }
                }
            }
            BlockState::ToolCall { mut body_bytes } => {
                if Some(tid) == self.ids.tool_close {
                    self.emit_tool_call(body_bytes, out);
                    return BlockState::Text { opened: false };
                }
                body_bytes.extend_from_slice(bytes);
                BlockState::ToolCall { body_bytes }
            }
            BlockState::Stopped => BlockState::Stopped,
        }
    }

    fn finish(&mut self, state: BlockState, out: &mut Vec<ParsedEvent>) {
        match state {
            BlockState::Thinking { opened } => self.close_thinking(opened, out),
            BlockState::Text { opened } => {
                let _ = self.close_text(opened, out);
            }
            BlockState::ToolCall { body_bytes } => {
                let raw = String::from_utf8_lossy(&body_bytes);
                if parse_qwen4_tool_call(&raw).is_some() {
                    self.emit_tool_call(body_bytes, out);
                }
            }
            BlockState::Stopped => {}
        }
    }
}

/// Streaming Qwen4 output parser backed by `StateMachineDriver`.
struct OutputParser {
    /// Owning move-consuming state machine driver.
    driver: StateMachineDriver<Qwen4ParserMachine>,
    /// True once a client stop sequence ended generation.
    stopped_by_sequence: bool,
    /// Total tokens generated inside the reasoning region.
    reasoning_tokens: usize,
}

impl OutputParser {
    /// Creates a new parser starting in `Thinking` when `thinking_enabled` or `Text` when off.
    fn new(ids: SpecialIds, stops: Vec<String>, thinking_enabled: bool) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_stop_bytes = stops.iter().map(String::len).max().unwrap_or(0);
        let machine = Qwen4ParserMachine {
            ids,
            utf8: Utf8Buffer::default(),
            stops,
            max_stop_bytes,
            stop_holdback: String::new(),
            stopped_by_sequence: false,
            reasoning_tokens: 0,
        };
        let initial = if thinking_enabled {
            BlockState::Thinking { opened: false }
        } else {
            BlockState::Text { opened: false }
        };
        Self {
            driver: StateMachineDriver::new(machine, initial),
            stopped_by_sequence: false,
            reasoning_tokens: 0,
        }
    }

    /// Processes one generated token `(token_id, bytes)` and appends events into `out`.
    fn feed_token(&mut self, token_id: i32, bytes: &[u8], out: &mut Vec<ParsedEvent>) {
        self.driver.feed(TokenId(token_id), bytes, out);
        self.stopped_by_sequence = self.driver.machine().stopped_by_sequence;
        self.reasoning_tokens = self.driver.machine().reasoning_tokens;
    }

    /// Closes any active block at end of generation.
    fn finish(&mut self, out: &mut Vec<ParsedEvent>) {
        self.driver.finish(out);
        self.stopped_by_sequence = self.driver.machine().stopped_by_sequence;
        self.reasoning_tokens = self.driver.machine().reasoning_tokens;
    }
}

// ---- OpenAI Chat Completions and Responses API serializers ----

/// Returns the current Unix epoch timestamp in seconds.
fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// Logs emitted tool-call count when non-zero.
fn log_tool_calls(request_id: u64, count: usize) {
    if count > 0 {
        engine::log(&format!(
            "req {request_id}: {count} tool call{}",
            if count == 1 { "" } else { "s" }
        ));
    }
}

/// Extracts freeform string input for a Responses `custom_tool_call`.
fn extract_custom_input(args_value: &Value, arguments_json: &str) -> String {
    if let Some(obj) = args_value.as_object() {
        if let Some(input) = obj.get("input").and_then(Value::as_str) {
            return input.to_string();
        }
        if obj.len() == 1
            && let Some(val) = obj.values().next().and_then(Value::as_str)
        {
            return val.to_string();
        }
    }
    arguments_json.to_string()
}

/// Builds a Chat Completions `usage` JSON object.
fn chat_usage_json(prompt_tokens: usize, reused_tokens: usize, completion_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": reused_tokens},
        "prompt_cache_hit_tokens": reused_tokens,
    })
}

/// Builds a Responses API `usage` JSON object.
fn responses_usage_json(
    prompt_tokens: usize,
    reused_tokens: usize,
    completion_tokens: usize,
    reasoning_tokens: usize,
) -> Value {
    json!({
        "input_tokens": prompt_tokens,
        "input_tokens_details": {"cached_tokens": reused_tokens},
        "output_tokens": completion_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        "total_tokens": prompt_tokens + completion_tokens,
    })
}

/// Formats one Chat Completions SSE `data:` frame.
fn chat_chunk_sse(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish_reason: Option<&str>,
    usage: Option<Value>,
) -> String {
    let mut chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason,
        }],
    });
    if let Some(u) = usage {
        chunk["usage"] = u;
    }
    format!("data: {chunk}\n\n")
}

/// Formats one Responses API `response.failed` SSE frame.
fn responses_failed_sse(
    code: &str,
    message: &str,
    response_id: &str,
    model_id: &str,
    created_at: u64,
    seq: usize,
) -> String {
    let ev = json!({
        "type": "response.failed",
        "sequence_number": seq,
        "response": {
            "id": response_id,
            "object": "response",
            "created_at": created_at,
            "status": "failed",
            "model": model_id,
            "output": [],
            "error": {"code": code, "message": message},
            "incomplete_details": null,
        },
    });
    format!("event: response.failed\ndata: {ev}\n\n")
}

/// Maps worker finish reason and tool-call presence to the Chat Completions string.
const fn chat_finish_str(reason: FinishReason, tool_calls: usize) -> &'static str {
    match reason {
        FinishReason::Length => "length",
        _ if tool_calls > 0 => "tool_calls",
        _ => "stop",
    }
}

/// Stateful encoder converting `ParsedEvent` items into OpenAI Responses SSE frames.
struct ResponsesWriter {
    /// Response identifier (`resp_...`).
    response_id: String,
    /// Model identifier echoed in payloads.
    model_id: String,
    /// Unix creation timestamp in seconds.
    created_at: u64,
    /// Monotonic SSE sequence number.
    sequence: usize,
    /// Custom and namespaced tool mapping metadata.
    tool_meta: ResponsesToolMeta,
    /// Completed output items accumulated in order.
    output_items: Vec<Value>,
    /// Active open reasoning or message item `(item_id, output_index, is_thinking, text)`.
    active: Option<(String, usize, bool, String)>,
    /// Count of emitted tool calls.
    tool_call_count: usize,
}

impl ResponsesWriter {
    /// Initializes a new Responses writer.
    fn new(
        response_id: String,
        model_id: String,
        created_at: u64,
        tool_meta: ResponsesToolMeta,
    ) -> Self {
        Self {
            response_id,
            model_id,
            created_at,
            sequence: 0,
            tool_meta,
            output_items: Vec::new(),
            active: None,
            tool_call_count: 0,
        }
    }

    /// Formats one Responses SSE event and advances `sequence`.
    fn emit(&mut self, event_type: &str, mut body: Value) -> String {
        let seq = self.sequence;
        self.sequence += 1;
        body["type"] = Value::String(event_type.to_string());
        body["sequence_number"] = json!(seq);
        format!("event: {event_type}\ndata: {body}\n\n")
    }

    /// Builds a Responses API response envelope JSON object.
    fn envelope(
        &self,
        status: &str,
        incomplete_reason: Option<&str>,
        usage: Option<Value>,
    ) -> Value {
        json!({
            "id": self.response_id,
            "object": "response",
            "created_at": self.created_at,
            "status": status,
            "error": null,
            "incomplete_details": incomplete_reason.map(|r| json!({"reason": r})),
            "model": self.model_id,
            "output": self.output_items,
            "usage": usage,
        })
    }

    /// Appends `response.created` and `response.in_progress` frames.
    fn start(&mut self, frames: &mut Vec<String>) {
        let resp = self.envelope("in_progress", None, None);
        frames.push(self.emit("response.created", json!({"response": resp.clone()})));
        frames.push(self.emit("response.in_progress", json!({"response": resp})));
    }

    /// Translates one `ParsedEvent` into Responses SSE frames and output items.
    fn handle(&mut self, ev: ParsedEvent, frames: &mut Vec<String>) {
        match ev {
            ParsedEvent::ThinkingStart => {
                let item_id = generate_random_id("rs_");
                let idx = self.output_items.len();
                frames.push(self.emit(
                    "response.output_item.added",
                    json!({
                        "output_index": idx,
                        "item": {"id": item_id, "type": "reasoning", "status": "in_progress", "summary": [], "content": []}
                    }),
                ));
                frames.push(self.emit(
                    "response.content_part.added",
                    json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "content_index": 0,
                        "part": {"type": "reasoning_text", "text": ""}
                    }),
                ));
                self.active = Some((item_id, idx, true, String::new()));
            }
            ParsedEvent::ThinkingDelta(delta) => {
                if let Some((item_id, idx, true, text)) = self.active.as_mut() {
                    text.push_str(&delta);
                    let (id, oi) = (item_id.clone(), *idx);
                    frames.push(self.emit(
                        "response.reasoning_text.delta",
                        json!({"item_id": id, "output_index": oi, "content_index": 0, "delta": delta}),
                    ));
                }
            }
            ParsedEvent::ThinkingEnd => {
                if let Some((item_id, idx, true, text)) = self.active.take() {
                    frames.push(self.emit(
                        "response.reasoning_text.done",
                        json!({"item_id": item_id, "output_index": idx, "content_index": 0, "text": text}),
                    ));
                    frames.push(self.emit(
                        "response.content_part.done",
                        json!({
                            "item_id": item_id,
                            "output_index": idx,
                            "content_index": 0,
                            "part": {"type": "reasoning_text", "text": text}
                        }),
                    ));
                    let completed = json!({
                        "id": item_id,
                        "type": "reasoning",
                        "status": "completed",
                        "summary": [],
                        "content": [{"type": "reasoning_text", "text": text}],
                    });
                    self.output_items.push(completed.clone());
                    frames.push(self.emit(
                        "response.output_item.done",
                        json!({"output_index": idx, "item": completed}),
                    ));
                }
            }
            ParsedEvent::TextStart => {
                let item_id = generate_random_id("msg_");
                let idx = self.output_items.len();
                frames.push(self.emit(
                    "response.output_item.added",
                    json!({
                        "output_index": idx,
                        "item": {"id": item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}
                    }),
                ));
                frames.push(self.emit(
                    "response.content_part.added",
                    json!({
                        "item_id": item_id,
                        "output_index": idx,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []}
                    }),
                ));
                self.active = Some((item_id, idx, false, String::new()));
            }
            ParsedEvent::TextDelta(delta) => {
                if let Some((item_id, idx, false, text)) = self.active.as_mut() {
                    text.push_str(&delta);
                    let (id, oi) = (item_id.clone(), *idx);
                    frames.push(self.emit(
                        "response.output_text.delta",
                        json!({"item_id": id, "output_index": oi, "content_index": 0, "delta": delta}),
                    ));
                }
            }
            ParsedEvent::TextEnd => {
                if let Some((item_id, idx, false, text)) = self.active.take() {
                    frames.push(self.emit(
                        "response.output_text.done",
                        json!({"item_id": item_id, "output_index": idx, "content_index": 0, "text": text}),
                    ));
                    frames.push(self.emit(
                        "response.content_part.done",
                        json!({
                            "item_id": item_id,
                            "output_index": idx,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": text, "annotations": []}
                        }),
                    ));
                    let completed = json!({
                        "id": item_id,
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text, "annotations": []}],
                    });
                    self.output_items.push(completed.clone());
                    frames.push(self.emit(
                        "response.output_item.done",
                        json!({"output_index": idx, "item": completed}),
                    ));
                }
            }
            ParsedEvent::ToolCall {
                call_id,
                name,
                arguments,
                args_value,
            } => {
                self.tool_call_count += 1;
                let idx = self.output_items.len();
                if self.tool_meta.custom_tools.contains(&name) {
                    let item_id = generate_random_id("ctc_");
                    let input = extract_custom_input(&args_value, &arguments);
                    frames.push(self.emit(
                        "response.output_item.added",
                        json!({
                            "output_index": idx,
                            "item": {"id": item_id, "type": "custom_tool_call", "status": "in_progress", "call_id": call_id, "name": name, "input": ""}
                        }),
                    ));
                    frames.push(self.emit(
                        "response.custom_tool_call_input.delta",
                        json!({"item_id": item_id, "output_index": idx, "delta": input}),
                    ));
                    frames.push(self.emit(
                        "response.custom_tool_call_input.done",
                        json!({"item_id": item_id, "output_index": idx, "input": input}),
                    ));
                    let completed = json!({
                        "id": item_id,
                        "type": "custom_tool_call",
                        "status": "completed",
                        "call_id": call_id,
                        "name": name,
                        "input": input,
                    });
                    self.output_items.push(completed.clone());
                    frames.push(self.emit(
                        "response.output_item.done",
                        json!({"output_index": idx, "item": completed}),
                    ));
                } else {
                    let item_id = generate_random_id("fc_");
                    let (fn_name, ns) = match self.tool_meta.namespaced_tools.get(&name) {
                        Some((n, b)) => (b.clone(), Some(n.clone())),
                        None => (name.clone(), None),
                    };
                    let mut added = json!({
                        "id": item_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": call_id,
                        "name": fn_name,
                        "arguments": "",
                    });
                    if let Some(ref n) = ns {
                        added["namespace"] = Value::String(n.clone());
                    }
                    frames.push(self.emit(
                        "response.output_item.added",
                        json!({"output_index": idx, "item": added}),
                    ));
                    frames.push(self.emit(
                        "response.function_call_arguments.delta",
                        json!({"item_id": item_id, "output_index": idx, "delta": arguments}),
                    ));
                    frames.push(self.emit(
                        "response.function_call_arguments.done",
                        json!({"item_id": item_id, "output_index": idx, "name": fn_name, "arguments": arguments}),
                    ));
                    let mut completed = json!({
                        "id": item_id,
                        "type": "function_call",
                        "status": "completed",
                        "call_id": call_id,
                        "name": fn_name,
                        "arguments": arguments,
                    });
                    if let Some(n) = ns {
                        completed["namespace"] = Value::String(n);
                    }
                    self.output_items.push(completed.clone());
                    frames.push(self.emit(
                        "response.output_item.done",
                        json!({"output_index": idx, "item": completed}),
                    ));
                }
            }
        }
    }

    /// Emits `response.completed` or `response.incomplete`.
    fn finish(
        &mut self,
        incomplete: bool,
        prompt_tokens: usize,
        reused_tokens: usize,
        completion_tokens: usize,
        reasoning_tokens: usize,
        frames: &mut Vec<String>,
    ) {
        let usage = responses_usage_json(
            prompt_tokens,
            reused_tokens,
            completion_tokens,
            reasoning_tokens,
        );
        if incomplete {
            let resp = self.envelope("incomplete", Some("max_output_tokens"), Some(usage));
            frames.push(self.emit("response.incomplete", json!({"response": resp})));
        } else {
            let resp = self.envelope("completed", None, Some(usage));
            frames.push(self.emit("response.completed", json!({"response": resp})));
        }
    }
}

/// Streams a Qwen4 response as SSE frames for Chat Completions or Responses API.
pub fn stream_response(
    request: PreparedRequest,
    cancel: worker::CancelGuard,
    events: UnboundedReceiver<Event>,
    keepalive: Duration,
) -> Response {
    match request.api {
        Api::ChatCompletions => stream_chat(request, cancel, events, keepalive),
        Api::Responses => stream_responses(request, cancel, events, keepalive),
    }
}

/// Streams Chat Completions SSE chunks.
fn stream_chat(
    request: PreparedRequest,
    cancel: worker::CancelGuard,
    mut events: UnboundedReceiver<Event>,
    keepalive: Duration,
) -> Response {
    let request_id = cancel.id();
    let response_id = generate_random_id("chatcmpl-");
    let created = unix_now();
    let model_id = request.model_id.clone();
    let include_usage = request.include_usage;
    let tokenizer = request.tokenizer;
    let ids = SpecialIds::from_tokenizer(tokenizer);
    let mut parser = OutputParser::new(ids, request.stop, !request.effort.is_off());

    let body = async_stream::stream! {
        let _cancel = cancel;
        let first = loop {
            match tokio::time::timeout(keepalive, events.recv()).await {
                Ok(ev) => break ev,
                Err(_) => yield Ok::<String, std::io::Error>(": waiting\n\n".into()),
            }
        };
        let first = match first {
            Some(Event::Failed(msg)) => {
                yield Ok(format!("data: {}\n\ndata: [DONE]\n\n", format_error_json("server_error", &msg)));
                return;
            }
            Some(Event::Refused(msg)) => {
                yield Ok(format!("data: {}\n\ndata: [DONE]\n\n", format_error_json("invalid_request_error", &msg)));
                return;
            }
            Some(ev) => ev,
            None => return,
        };

        let mut prompt_tokens = 0usize;
        let mut reused_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut sent_role = false;
        let mut tool_calls = 0usize;
        let mut finish_reason = FinishReason::StopToken;
        let mut server_stop = false;
        let mut parsed = Vec::new();
        let mut next = Some(first);

        loop {
            let ev = match next.take() {
                Some(ev) => ev,
                None => match events.recv().await {
                    Some(ev) => ev,
                    None => break,
                },
            };
            match ev {
                Event::DecodingStarted { prompt_tokens: pt, reused_tokens: rt } => {
                    prompt_tokens = pt;
                    reused_tokens = rt;
                }
                Event::Tokens(token_ids) => {
                    completion_tokens += token_ids.len();
                    for id in token_ids {
                        let bytes = tokenizer.token_bytes(id as i32);
                        parser.feed_token(id as i32, bytes, &mut parsed);
                    }
                    for item in parsed.drain(..) {
                        if let Some(frame) = format_chat_sse_delta(
                            item,
                            &response_id,
                            created,
                            &model_id,
                            &mut sent_role,
                            &mut tool_calls,
                        ) {
                            yield Ok(frame);
                        }
                    }
                    if parser.stopped_by_sequence {
                        finish_reason = FinishReason::StopToken;
                        break;
                    }
                }
                Event::Done { reason } => {
                    finish_reason = reason;
                    if reason == FinishReason::ServerStop {
                        server_stop = true;
                    } else if reason == FinishReason::StopToken {
                        completion_tokens += 1;
                    }
                    break;
                }
                Event::Failed(msg) => {
                    yield Ok(format!("data: {}\n\ndata: [DONE]\n\n", format_error_json("server_error", &msg)));
                    return;
                }
                Event::Refused(msg) => {
                    yield Ok(format!("data: {}\n\ndata: [DONE]\n\n", format_error_json("invalid_request_error", &msg)));
                    return;
                }
                Event::Decided { .. }
                | Event::PartialImage { .. }
                | Event::Image { .. }
                | Event::ImagesDone
                | Event::VideoStarted
                | Event::Video(_) => {}
            }
        }

        if server_stop {
            yield Ok(format!("data: {}\n\ndata: [DONE]\n\n", format_error_json("server_error", "the server is stopping")));
            return;
        }
        parser.finish(&mut parsed);
        for item in parsed.drain(..) {
            if let Some(frame) = format_chat_sse_delta(
                item,
                &response_id,
                created,
                &model_id,
                &mut sent_role,
                &mut tool_calls,
            ) {
                yield Ok(frame);
            }
        }
        if !sent_role {
            yield Ok(chat_chunk_sse(&response_id, created, &model_id, json!({"role": "assistant"}), None, None));
        }
        log_tool_calls(request_id, tool_calls);
        yield Ok(chat_chunk_sse(
            &response_id,
            created,
            &model_id,
            json!({}),
            Some(chat_finish_str(finish_reason, tool_calls)),
            None,
        ));
        if include_usage {
            yield Ok(format!(
                "data: {}\n\n",
                json!({
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [],
                    "usage": chat_usage_json(prompt_tokens, reused_tokens, completion_tokens),
                })
            ));
        }
        yield Ok("data: [DONE]\n\n".into());
    };

    axum::response::Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(body))
        .expect("valid SSE response")
}

/// Formats one `ParsedEvent` into a Chat Completions SSE chunk when visible.
fn format_chat_sse_delta(
    item: ParsedEvent,
    response_id: &str,
    created: u64,
    model_id: &str,
    sent_role: &mut bool,
    tool_calls: &mut usize,
) -> Option<String> {
    let mut delta = match item {
        ParsedEvent::ThinkingDelta(text) => json!({"reasoning_content": text}),
        ParsedEvent::TextDelta(text) => json!({"content": text}),
        ParsedEvent::ToolCall {
            call_id,
            name,
            arguments,
            ..
        } => {
            let idx = *tool_calls;
            *tool_calls += 1;
            json!({
                "tool_calls": [{
                    "index": idx,
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }]
            })
        }
        ParsedEvent::ThinkingStart
        | ParsedEvent::ThinkingEnd
        | ParsedEvent::TextStart
        | ParsedEvent::TextEnd => return None,
    };
    if !*sent_role {
        *sent_role = true;
        delta["role"] = Value::String("assistant".into());
    }
    Some(chat_chunk_sse(
        response_id,
        created,
        model_id,
        delta,
        None,
        None,
    ))
}

/// Streams OpenAI Responses API SSE frames.
fn stream_responses(
    request: PreparedRequest,
    cancel: worker::CancelGuard,
    mut events: UnboundedReceiver<Event>,
    keepalive: Duration,
) -> Response {
    let request_id = cancel.id();
    let response_id = generate_random_id("resp_");
    let created = unix_now();
    let model_id = request.model_id.clone();
    let tokenizer = request.tokenizer;
    let ids = SpecialIds::from_tokenizer(tokenizer);
    let mut parser = OutputParser::new(ids, request.stop, !request.effort.is_off());
    let mut writer = ResponsesWriter::new(
        response_id.clone(),
        model_id.clone(),
        created,
        request.tool_meta,
    );

    let body = async_stream::stream! {
        let _cancel = cancel;
        let first = loop {
            match tokio::time::timeout(keepalive, events.recv()).await {
                Ok(ev) => break ev,
                Err(_) => yield Ok::<String, std::io::Error>(": waiting\n\n".into()),
            }
        };
        let first = match first {
            Some(Event::Failed(msg)) => {
                yield Ok(responses_failed_sse("server_error", &msg, &response_id, &model_id, created, 0));
                return;
            }
            Some(Event::Refused(msg)) => {
                yield Ok(responses_failed_sse("invalid_request_error", &msg, &response_id, &model_id, created, 0));
                return;
            }
            Some(ev) => ev,
            None => return,
        };

        let mut frames = Vec::new();
        writer.start(&mut frames);
        for f in frames.drain(..) {
            yield Ok(f);
        }

        let mut prompt_tokens = 0usize;
        let mut reused_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut finish_reason = FinishReason::StopToken;
        let mut server_stop = false;
        let mut parsed = Vec::new();
        let mut next = Some(first);

        loop {
            let ev = match next.take() {
                Some(ev) => ev,
                None => match events.recv().await {
                    Some(ev) => ev,
                    None => break,
                },
            };
            match ev {
                Event::DecodingStarted { prompt_tokens: pt, reused_tokens: rt } => {
                    prompt_tokens = pt;
                    reused_tokens = rt;
                }
                Event::Tokens(token_ids) => {
                    completion_tokens += token_ids.len();
                    for id in token_ids {
                        let bytes = tokenizer.token_bytes(id as i32);
                        parser.feed_token(id as i32, bytes, &mut parsed);
                    }
                    for item in parsed.drain(..) {
                        writer.handle(item, &mut frames);
                    }
                    for f in frames.drain(..) {
                        yield Ok(f);
                    }
                    if parser.stopped_by_sequence {
                        finish_reason = FinishReason::StopToken;
                        break;
                    }
                }
                Event::Done { reason } => {
                    finish_reason = reason;
                    if reason == FinishReason::ServerStop {
                        server_stop = true;
                    } else if reason == FinishReason::StopToken {
                        completion_tokens += 1;
                    }
                    break;
                }
                Event::Failed(msg) => {
                    yield Ok(responses_failed_sse("server_error", &msg, &response_id, &model_id, created, writer.sequence));
                    return;
                }
                Event::Refused(msg) => {
                    yield Ok(responses_failed_sse("invalid_request_error", &msg, &response_id, &model_id, created, writer.sequence));
                    return;
                }
                Event::Decided { .. }
                | Event::PartialImage { .. }
                | Event::Image { .. }
                | Event::ImagesDone
                | Event::VideoStarted
                | Event::Video(_) => {}
            }
        }

        if server_stop {
            yield Ok(responses_failed_sse("server_error", "the server is stopping", &response_id, &model_id, created, writer.sequence));
            return;
        }
        parser.finish(&mut parsed);
        for item in parsed.drain(..) {
            writer.handle(item, &mut frames);
        }
        log_tool_calls(request_id, writer.tool_call_count);
        writer.finish(
            finish_reason == FinishReason::Length,
            prompt_tokens,
            reused_tokens,
            completion_tokens,
            parser.reasoning_tokens,
            &mut frames,
        );
        for f in frames.drain(..) {
            yield Ok(f);
        }
    };

    axum::response::Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(body))
        .expect("valid SSE response")
}

/// Collects a full non-streaming Qwen4 JSON response for either OpenAI API.
pub async fn collect_response(
    request: PreparedRequest,
    cancel: worker::CancelGuard,
    mut events: UnboundedReceiver<Event>,
) -> Response {
    let request_id = cancel.id();
    let first = match events.recv().await {
        Some(Event::Failed(msg)) => {
            return build_error_response(StatusCode::SERVICE_UNAVAILABLE, "server_error", &msg);
        }
        Some(Event::Refused(msg)) => {
            return build_error_response(StatusCode::BAD_REQUEST, "invalid_request_error", &msg);
        }
        Some(ev) => ev,
        None => {
            return build_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "the request ended without an answer",
            );
        }
    };

    let tokenizer = request.tokenizer;
    let ids = SpecialIds::from_tokenizer(tokenizer);
    let mut parser = OutputParser::new(ids, request.stop, !request.effort.is_off());
    let mut prompt_tokens = 0usize;
    let mut reused_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut finish_reason = FinishReason::StopToken;
    let mut parsed = Vec::new();
    let mut next = Some(first);

    loop {
        let ev = match next.take() {
            Some(ev) => ev,
            None => match events.recv().await {
                Some(ev) => ev,
                None => break,
            },
        };
        match ev {
            Event::DecodingStarted {
                prompt_tokens: pt,
                reused_tokens: rt,
            } => {
                prompt_tokens = pt;
                reused_tokens = rt;
            }
            Event::Tokens(token_ids) => {
                completion_tokens += token_ids.len();
                for id in token_ids {
                    let bytes = tokenizer.token_bytes(id as i32);
                    parser.feed_token(id as i32, bytes, &mut parsed);
                }
                if parser.stopped_by_sequence {
                    finish_reason = FinishReason::StopToken;
                    break;
                }
            }
            Event::Done { reason } => {
                if reason == FinishReason::ServerStop {
                    return build_error_response(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "server_error",
                        "the server is stopping",
                    );
                }
                if reason == FinishReason::StopToken {
                    completion_tokens += 1;
                }
                finish_reason = reason;
                break;
            }
            Event::Failed(msg) => {
                return build_error_response(StatusCode::SERVICE_UNAVAILABLE, "server_error", &msg);
            }
            Event::Refused(msg) => {
                return build_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    &msg,
                );
            }
            Event::Decided { .. }
            | Event::PartialImage { .. }
            | Event::Image { .. }
            | Event::ImagesDone
            | Event::VideoStarted
            | Event::Video(_) => {}
        }
    }
    parser.finish(&mut parsed);

    let created = unix_now();
    let payload = match request.api {
        Api::ChatCompletions => {
            let mut reasoning = String::new();
            let mut content = String::new();
            let mut tool_calls = Vec::new();
            for item in parsed {
                match item {
                    ParsedEvent::ThinkingDelta(t) => reasoning.push_str(&t),
                    ParsedEvent::TextDelta(t) => content.push_str(&t),
                    ParsedEvent::ToolCall {
                        call_id,
                        name,
                        arguments,
                        ..
                    } => {
                        tool_calls.push(json!({
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": arguments},
                        }));
                    }
                    _ => {}
                }
            }
            log_tool_calls(request_id, tool_calls.len());
            let mut message = json!({
                "role": "assistant",
                "content": if content.is_empty() && !tool_calls.is_empty() { Value::Null } else { Value::String(content) },
            });
            if !reasoning.is_empty() {
                message["reasoning_content"] = Value::String(reasoning);
            }
            if !tool_calls.is_empty() {
                message["tool_calls"] = Value::Array(tool_calls.clone());
            }
            json!({
                "id": generate_random_id("chatcmpl-"),
                "object": "chat.completion",
                "created": created,
                "model": request.model_id,
                "choices": [{
                    "index": 0,
                    "message": message,
                    "finish_reason": chat_finish_str(finish_reason, tool_calls.len()),
                }],
                "usage": chat_usage_json(prompt_tokens, reused_tokens, completion_tokens),
            })
        }
        Api::Responses => {
            let mut writer = ResponsesWriter::new(
                generate_random_id("resp_"),
                request.model_id,
                created,
                request.tool_meta,
            );
            let mut ignored_frames = Vec::new();
            for item in parsed {
                writer.handle(item, &mut ignored_frames);
            }
            log_tool_calls(request_id, writer.tool_call_count);
            let usage = responses_usage_json(
                prompt_tokens,
                reused_tokens,
                completion_tokens,
                parser.reasoning_tokens,
            );
            if finish_reason == FinishReason::Length {
                writer.envelope("incomplete", Some("max_output_tokens"), Some(usage))
            } else {
                writer.envelope("completed", None, Some(usage))
            }
        }
    };

    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        payload.to_string(),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Canonical test special token IDs matching Qwen4's checkpoint vocabulary.
    const TEST_IDS: SpecialIds = SpecialIds {
        think_close: Some(248_069),
        tool_open: Some(248_058),
        tool_close: Some(248_059),
        im_end: Some(248_046),
        endoftext: Some(248_044),
    };

    #[test]
    fn thinking_control_matrix_matches_encoding_qwen4() {
        use ReasoningEffort::*;
        assert_eq!(normalize_thinking_controls(None, None, High).unwrap(), High);
        assert_eq!(
            normalize_thinking_controls(None, Some(Off), High).unwrap(),
            Off
        );
        assert_eq!(
            normalize_thinking_controls(None, Some(Low), High).unwrap(),
            Low
        );
        assert_eq!(
            normalize_thinking_controls(None, Some(High), High).unwrap(),
            High
        );
        assert_eq!(
            normalize_thinking_controls(None, Some(XHigh), High).unwrap(),
            XHigh
        );
        assert_eq!(
            normalize_thinking_controls(Some(false), None, High).unwrap(),
            Off
        );
        assert_eq!(
            normalize_thinking_controls(Some(false), Some(Off), High).unwrap(),
            Off
        );
        assert!(normalize_thinking_controls(Some(false), Some(Low), High).is_err());
        assert!(normalize_thinking_controls(Some(false), Some(High), High).is_err());
        assert!(normalize_thinking_controls(Some(false), Some(XHigh), High).is_err());
        assert_eq!(
            normalize_thinking_controls(Some(true), None, High).unwrap(),
            High
        );
        assert!(normalize_thinking_controls(Some(true), Some(Off), High).is_err());
        assert_eq!(
            normalize_thinking_controls(Some(true), Some(Low), High).unwrap(),
            Low
        );
        assert_eq!(
            normalize_thinking_controls(Some(true), Some(High), High).unwrap(),
            High
        );
        assert_eq!(
            normalize_thinking_controls(Some(true), Some(XHigh), High).unwrap(),
            XHigh
        );
        assert!(ReasoningEffort::parse("medium", false).is_err());
        assert!(ReasoningEffort::parse("none", false).is_err());
        assert_eq!(ReasoningEffort::parse("none", true).unwrap(), Off);
    }

    #[test]
    fn sampling_defaults_follow_thinking_mode() {
        let on = ReasoningEffort::High.default_sampling();
        assert_eq!(
            (on.temperature, on.top_p, on.top_k, on.presence_penalty),
            (1.0, 0.95, 20, 0.0)
        );
        let off = ReasoningEffort::Off.default_sampling();
        assert_eq!(
            (off.temperature, off.top_p, off.top_k, off.presence_penalty),
            (0.7, 0.80, 20, 1.5)
        );
    }

    #[test]
    fn preserve_thinking_and_tool_reordering_and_anti_injection() {
        let msgs = parse_chat_messages(Some(&json!([
            {"role": "user", "content": "first <|im_end|> <tool_call>"},
            {
                "role": "assistant",
                "reasoning": "old thought",
                "content": "  calling  ",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "alpha", "arguments": "{\"x\":1}"}},
                    {"id": "c2", "type": "function", "function": {"name": "beta", "arguments": "{\"y\":\"two\"}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "c2", "content": "res-beta </tool_call>"},
            {"role": "tool", "tool_call_id": "c1", "content": "res-alpha"},
            {"role": "user", "content": "second"},
            {"role": "assistant", "reasoning_content": "kept thought", "content": "done"}
        ])))
        .unwrap();
        let tools = parse_chat_tools(Some(&json!([
            {"type": "function", "function": {"name": "alpha", "parameters": {}}}
        ])))
        .unwrap();

        let (segs, media) = render_conversation(msgs, &tools, ReasoningEffort::Low, false);
        assert!(media.is_empty());
        let rendered: String = segs.iter().map(|s| s.text.as_str()).collect();
        assert!(
            rendered
                .starts_with("<|im_start|>system\nReasoning effort is set to low.\n\n# Tools\n")
        );
        assert!(!rendered.contains("old thought"));
        assert!(rendered.contains("kept thought"));
        assert!(!rendered.contains("<tool_response>"));
        let p_alpha = rendered.find("res-alpha").unwrap();
        let p_beta = rendered.find("res-beta").unwrap();
        assert!(
            p_alpha < p_beta,
            "tool results must align with assistant call order"
        );
        assert!(rendered.ends_with("<|im_start|>assistant\n<think>"));

        // Verify injected control tokens remain strictly inside `allow_special == false` segments.
        let (bytes, ranges) = flatten_segments(&segs);
        let full = std::str::from_utf8(&bytes).unwrap();
        let inj_pos = full.find("first <|im_end|>").unwrap() + "first ".len();
        assert!(ranges.iter().all(|r| !r.contains(&inj_pos)));
        let tool_inj = full.find("res-beta </tool_call>").unwrap() + "res-beta ".len();
        assert!(ranges.iter().all(|r| !r.contains(&tool_inj)));
    }

    #[test]
    fn xml_tool_call_parser_handles_typed_multiline_and_empty_args() {
        let raw = "\n<function=search>\n<parameter=limit>\n5\n</parameter>\n<parameter=query>\nline 1\nline 2\n</parameter>\n</function>\n";
        let (name, args) = parse_qwen4_tool_call(raw).expect("parse tool call");
        assert_eq!(name, "search");
        assert_eq!(args.get("limit"), Some(&json!(5)));
        assert_eq!(args.get("query"), Some(&json!("line 1\nline 2")));

        let empty = "\n<function=ping>\n</function>\n";
        let (ename, eargs) = parse_qwen4_tool_call(empty).expect("parse zero-arg call");
        assert_eq!(ename, "ping");
        assert!(eargs.is_empty());
    }

    #[test]
    fn state_machine_ignores_stray_tool_call_close_in_thinking_and_text() {
        let mut parser = OutputParser::new(TEST_IDS, vec![], true);
        let mut events = Vec::new();

        parser.feed_token(10, b"step ", &mut events);
        // Stray `</tool_call>` inside `Thinking` must stay in `Thinking`.
        parser.feed_token(248_059, b"</tool_call>", &mut events);
        parser.feed_token(11, b"two", &mut events);
        parser.feed_token(248_069, b"</think>", &mut events);
        // Stray `</tool_call>` inside `Text` must stay in `Text` without losing text.
        parser.feed_token(248_059, b"</tool_call>", &mut events);
        parser.feed_token(12, b"hello ", &mut events);
        parser.feed_token(248_059, b"</tool_call>", &mut events);
        parser.feed_token(13, b"world", &mut events);
        // Split valid tool call follows cleanly.
        parser.feed_token(248_058, b"<tool_call>", &mut events);
        parser.feed_token(
            14,
            b"\n<function=get_time>\n<parameter=tz>\nUTC\n</parameter>\n</function>\n",
            &mut events,
        );
        parser.feed_token(248_059, b"</tool_call>", &mut events);
        parser.feed_token(248_046, b"<|im_end|>", &mut events);
        parser.finish(&mut events);

        assert_eq!(parser.reasoning_tokens, 2);
        assert_eq!(events[0], ParsedEvent::ThinkingStart);
        assert_eq!(events[1], ParsedEvent::ThinkingDelta("step ".into()));
        assert_eq!(events[2], ParsedEvent::ThinkingDelta("two".into()));
        assert_eq!(events[3], ParsedEvent::ThinkingEnd);
        assert_eq!(events[4], ParsedEvent::TextStart);
        assert_eq!(events[5], ParsedEvent::TextDelta("hello ".into()));
        assert_eq!(events[6], ParsedEvent::TextDelta("world".into()));
        assert_eq!(events[7], ParsedEvent::TextEnd);
        match &events[8] {
            ParsedEvent::ToolCall {
                name, args_value, ..
            } => {
                assert_eq!(name, "get_time");
                assert_eq!(args_value, &json!({"tz": "UTC"}));
            }
            other => panic!("expected ToolCall, got {other:?}"),
        }
        assert_eq!(events.len(), 9);
    }

    #[test]
    fn state_machine_handles_empty_think_utf8_splits_and_stop_sequences() {
        let mut parser = OutputParser::new(TEST_IDS, vec!["STOP".into()], true);
        let mut events = Vec::new();
        // Immediate `</think>` suppresses empty reasoning item.
        parser.feed_token(248_069, b"</think>", &mut events);
        // Split 4-byte emoji UTF-8 across two tokens.
        let emoji = "ok 😀 ST".as_bytes();
        parser.feed_token(20, &emoji[..5], &mut events);
        parser.feed_token(21, &emoji[5..], &mut events);
        parser.feed_token(22, b"OP trailing", &mut events);
        parser.finish(&mut events);

        assert!(parser.stopped_by_sequence);
        let text: String = events
            .iter()
            .filter_map(|e| match e {
                ParsedEvent::TextDelta(t) => Some(t.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(text, "ok 😀 ");
        assert!(
            events
                .iter()
                .all(|e| !matches!(e, ParsedEvent::ThinkingStart))
        );
    }

    #[test]
    fn video_blocks_render_midpoint_timestamps_and_placeholder_pads() {
        let msg = Message {
            role: Role::User,
            tool_call_id: None,
            reasoning_content: String::new(),
            parts: vec![
                ContentPart::Video(vec![(vec![1, 2], 0.25), (vec![3, 4], 1.25)]),
                ContentPart::Text("describe".into()),
            ],
            tool_calls: Vec::new(),
        };
        let (segs, media) = render_conversation(vec![msg], &[], ReasoningEffort::Off, true);
        assert_eq!(media.len(), 2);
        let s: String = segs.iter().map(|seg| seg.text.as_str()).collect();
        assert!(s.contains("<0.2 seconds><|vision_start|><|image_pad|><|vision_end|><1.2 seconds><|vision_start|><|image_pad|><|vision_end|>describe"));
        assert!(s.ends_with("<|im_start|>assistant\n<think></think>"));
    }
}
