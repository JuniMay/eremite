//! The chat formats of the served models.
//! A chat format turns a request's JSON into prompt tokens and sampling
//! settings.
//! It also turns the worker's events into the API's response.
//! Each model family has its own chat format.
//! A family's format renders the family's chat template.
//! A chat template is the text form in which a model reads a conversation.
//! The format also reads the reasoning and tool calls in the model's output.
//! deepseek.rs holds the DeepSeek V4.1 format.
//! That format uses the deepseek-recipe crate.
//! inkling2.rs holds the Inkling-2-Mini format.
//! qwen4.rs holds the Qwen4-35B-A3B format.
//! This file holds what every format shares: request checks, errors and
//! response ids.

pub mod deepseek;
pub mod inkling2;
pub mod qwen4;

use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::json;

/// The most tokens a response may have when its request sets no limit.
/// A response also ends where the model's context ends.
/// The reason for this value is unknown.
pub const DEFAULT_MAX_TOKENS: i64 = 262_144;
/// The number of random letters and digits in an id.
/// The reason for this value is unknown.
const RANDOM_ID_CHARS: usize = 24;

/// An error that ends a request before its response starts.
#[derive(Debug)]
pub struct Error {
    /// The HTTP status of the error's response.
    pub status: StatusCode,
    /// The text that tells the client what went wrong.
    pub message: String,
}

impl Error {
    /// Creates a new error with status 400 Bad Request and the text `message`.
    pub fn new_bad_request(message: impl Into<String>) -> Error {
        Error {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }
}

/// Decodes the bytes of a base64 data URL.
pub fn decode_data_url(url: &str) -> Result<Vec<u8>, Error> {
    let data = data_url::DataUrl::process(url)
        .map_err(|_| Error::new_bad_request("media require a base64 data URL"))?;
    data.decode_to_vec()
        .map(|(bytes, _)| bytes)
        .map_err(|_| Error::new_bad_request("media data is not valid base64"))
}

/// Reads a request's sampling settings from its JSON object `root`.
/// A value that the request sets replaces the model's default in `defaults`.
/// A missing or null value keeps the default.
/// Returns an error for a value of the wrong type or outside its range.
pub fn read_sampling(
    root: &serde_json::Map<String, serde_json::Value>,
    defaults: crate::worker::Sampling,
) -> Result<crate::worker::Sampling, Error> {
    use serde_json::Value;
    let read_finite_number = |key: &str, default: f64| match root.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| Error::new_bad_request(format!("{key} must be a finite number"))),
    };
    let read_nonnegative_integer = |key: &str, default: Option<u64>| match root.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| Error::new_bad_request(format!("{key} must be a nonnegative integer"))),
    };
    let temperature = read_finite_number("temperature", defaults.temperature)?;
    let top_p = read_finite_number("top_p", defaults.top_p)?;
    // temperature is at least 0. top_p is a probability from 0 to 1.
    if temperature < 0.0 || !(0.0..=1.0).contains(&top_p) {
        return Err(Error::new_bad_request(
            "temperature must be nonnegative and top_p must be in [0, 1]",
        ));
    }
    let top_k = read_nonnegative_integer("top_k", Some(defaults.top_k as u64))?.unwrap_or(0);
    if top_k > i32::MAX as u64 {
        return Err(Error::new_bad_request(
            "top_k exceeds the engine's integer range",
        ));
    }
    let min_p = read_finite_number("min_p", defaults.min_p)?;
    if !(0.0..=1.0).contains(&min_p) {
        return Err(Error::new_bad_request("min_p must be in [0, 1]"));
    }
    let presence_penalty = read_finite_number("presence_penalty", defaults.presence_penalty)?;
    if !(-2.0..=2.0).contains(&presence_penalty) {
        return Err(Error::new_bad_request(
            "presence_penalty must be in [-2, 2]",
        ));
    }
    let repetition_penalty = read_finite_number("repetition_penalty", defaults.repetition_penalty)?;
    if repetition_penalty <= 0.0 {
        return Err(Error::new_bad_request(
            "repetition_penalty must be positive",
        ));
    }
    Ok(crate::worker::Sampling {
        temperature,
        top_p,
        top_k: top_k as u32,
        min_p,
        presence_penalty,
        repetition_penalty,
        seed: read_nonnegative_integer("seed", defaults.seed)?,
    })
}

/// Reads a Chat Completions request's token limit from its JSON object `root`.
/// It takes `max_completion_tokens` when the request sets it.
/// Otherwise it takes `max_tokens`.
/// Both must be positive integers when set.
/// Returns `default` when the request sets neither.
pub fn read_token_limit(
    root: &serde_json::Map<String, serde_json::Value>,
    default: i64,
) -> Result<i64, Error> {
    use serde_json::Value;
    let read_positive_integer = |key: &str| match root.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_i64()
            .filter(|&n| n > 0)
            .map(Some)
            .ok_or_else(|| Error::new_bad_request(format!("{key} must be a positive integer"))),
    };
    let completion = read_positive_integer("max_completion_tokens")?;
    Ok(completion
        .or(read_positive_integer("max_tokens")?)
        .unwrap_or(default))
}

/// Reads a request's stop sequences from its `stop` value.
/// The value may be missing, one string, or an array of strings.
/// Returns an error for any other value.
pub fn read_stop_sequences(
    root: &serde_json::Map<String, serde_json::Value>,
) -> Result<Vec<String>, Error> {
    use serde_json::Value;
    match root.get("stop") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(values)) => values
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .map(String::from)
                    .ok_or_else(|| Error::new_bad_request("stop must contain only strings"))
            })
            .collect(),
        _ => Err(Error::new_bad_request(
            "stop must be a string or an array of strings",
        )),
    }
}

/// Formats an OpenAI error object as JSON text, with `error_type` and
/// `message`.
pub fn format_error_json(error_type: &str, message: &str) -> String {
    json!({"error": {"message": message, "type": error_type, "code": null}}).to_string()
}

/// Builds an HTTP error response with `status` and an OpenAI error object as
/// its JSON body.
pub fn build_error_response(status: StatusCode, error_type: &str, message: &str) -> Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        format_error_json(error_type, message),
    )
        .into_response()
}

/// The OpenAI API that a request came through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Api {
    /// The Chat Completions API, at /v1/chat/completions and /chat/completions.
    ChatCompletions,
    /// The Responses API, at /v1/responses and /responses.
    Responses,
}

/// Generates an id from `prefix` and 24 random ASCII letters and digits.
pub fn generate_random_id(prefix: &str) -> String {
    use rand::Rng;
    let random_chars: String = rand::rng()
        .sample_iter(&rand::distr::Alphanumeric)
        .take(RANDOM_ID_CHARS)
        .map(char::from)
        .collect();
    format!("{prefix}{random_chars}")
}

pub use crate::engine::Architecture as Family;

/// Request counts carried by every prepared chat request for HTTP request logs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RequestSummary {
    /// Number of input messages or Responses items parsed from the HTTP body.
    pub message_count: usize,
    /// Number of tool declarations kept for the model.
    pub tool_count: usize,
    /// Number of unsupported tool declarations omitted (Responses API).
    pub dropped_tool_count: usize,
    /// Whether the client requested server-sent event streaming.
    pub is_streamed: bool,
}

/// Prepared family-specific chat request ready to submit to the worker.
pub trait PreparedChatRequest: Sized {
    /// Returns the parsed counts and streaming flag for request logging.
    fn summary(&self) -> RequestSummary;
    /// Formats the resolved thinking mode or effort for the request log.
    fn describe_thinking(&self) -> String;
    /// Builds the worker request payload for model slot `model_index`.
    fn to_worker_request(
        &self,
        model_index: usize,
        note: String,
    ) -> Result<crate::worker::Request, Error>;
}

/// Shared contract every text-generating chat model family must implement.
pub trait ChatFormat {
    /// Family-specific prepared request returned by [`Self::prepare`].
    type Prepared: PreparedChatRequest;

    /// Returns the conversation role opened by special token `token`, or `None`.
    fn role_of_token(token: &str) -> Option<&'static str>;

    /// Validates, renders, and tokenizes an HTTP request body for `api`.
    fn prepare(
        &self,
        body: &[u8],
        tokenizer: crate::engine::Tokenizer,
        api: Api,
    ) -> Result<Self::Prepared, Error>;

    /// Formats a streamed SSE HTTP response from worker events.
    fn stream(
        request: Self::Prepared,
        cancel: crate::worker::CancelGuard,
        events: tokio::sync::mpsc::UnboundedReceiver<crate::worker::Event>,
        keepalive: std::time::Duration,
    ) -> Response;

    /// Collects all worker events into a single JSON HTTP response.
    fn collect(
        request: Self::Prepared,
        cancel: crate::worker::CancelGuard,
        events: tokio::sync::mpsc::UnboundedReceiver<crate::worker::Event>,
    ) -> impl std::future::Future<Output = Response> + Send;
}

/// Formats the standard HTTP arrival log line for any prepared chat request.
pub fn format_arrival_note(
    api: Api,
    arrival: u64,
    from: &str,
    prepared: &impl PreparedChatRequest,
) -> String {
    let summary = prepared.summary();
    let kind = match api {
        Api::ChatCompletions => format!(
            "{} messages, {} tools",
            summary.message_count, summary.tool_count
        ),
        Api::Responses => format!(
            "Responses API: {} input items, {} tools ({} not supported and left out)",
            summary.message_count, summary.tool_count, summary.dropped_tool_count
        ),
    };
    let delivery = if summary.is_streamed {
        "streamed"
    } else {
        "one response"
    };
    format!(
        "http {arrival} from {from}: {kind}, {delivery}; {}",
        prepared.describe_thinking()
    )
}

#[cfg(test)]
mod request_tests {
    use super::*;
    use crate::{engine::Tokenizer, worker::Sampling};

    #[test]
    fn the_worker_request_takes_the_requested_top_k_and_the_default_seed() {
        let Ok(dir) = std::env::var("EREMITE_CHECKPOINT") else {
            return;
        };
        let tokenizer = Tokenizer::open(&dir, Some(deepseek::IMAGE_TOKEN));
        let defaults = deepseek::Defaults {
            model_id: "deepseek".into(),
            sampling: Sampling {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 20,
                seed: Some(73),
                ..Sampling::default()
            },
            is_thinking_on: false,
        };
        let body = json!({"messages": [{"role": "user", "content": "Hi"}], "top_k": 31});
        let prepared = deepseek::prepare_request(
            &serde_json::to_vec(&body).unwrap(),
            &defaults,
            tokenizer,
            Api::ChatCompletions,
        )
        .unwrap();
        let request = prepared.build_worker_request(0, "test".into()).unwrap();
        assert_eq!(request.sampling.top_k, 31);
        assert_eq!(request.sampling.seed, Some(73));
    }

    #[test]
    fn prepare_request_rejects_malformed_token_limits_and_stop_sequences() {
        let Ok(dir) = std::env::var("EREMITE_CHECKPOINT") else {
            return;
        };
        let tokenizer = Tokenizer::open(&dir, Some(deepseek::IMAGE_TOKEN));
        let defaults = deepseek::Defaults {
            model_id: "deepseek".into(),
            sampling: Sampling {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                seed: None,
                ..Sampling::default()
            },
            is_thinking_on: false,
        };
        let mut accepted = Vec::new();
        for (key, value) in [
            ("max_tokens", json!(0)),
            ("max_tokens", json!(-1)),
            ("max_tokens", json!(1.5)),
            ("max_tokens", json!("12")),
            ("max_completion_tokens", json!(u64::MAX)),
            ("stop", json!(["end", 5])),
        ] {
            let mut body = json!({"messages": [{"role": "user", "content": "Hi"}]});
            body[key] = value;
            let bytes = serde_json::to_vec(&body).unwrap();
            if deepseek::prepare_request(&bytes, &defaults, tokenizer, Api::ChatCompletions).is_ok()
            {
                accepted.push(format!("DeepSeek accepted {body}"));
            }
        }
        assert!(accepted.is_empty(), "{}", accepted.join("; "));
    }

    #[test]
    fn read_sampling_parses_and_validates_min_p_and_penalties() {
        let defaults = Sampling::default();
        let ok = json!({
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.05,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.1
        });
        let parsed = read_sampling(ok.as_object().unwrap(), defaults).unwrap();
        assert_eq!(parsed.min_p, 0.05);
        assert_eq!(parsed.presence_penalty, 1.5);
        assert_eq!(parsed.repetition_penalty, 1.1);

        for bad in [
            json!({"min_p": -0.1}),
            json!({"min_p": 1.1}),
            json!({"presence_penalty": -2.1}),
            json!({"presence_penalty": 2.1}),
            json!({"repetition_penalty": 0.0}),
            json!({"repetition_penalty": -1.0}),
        ] {
            assert!(
                read_sampling(bad.as_object().unwrap(), defaults).is_err(),
                "expected rejection for {bad}"
            );
        }
    }
}
