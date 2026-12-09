//! eremite-server: the OpenAI Chat Completions, Responses and Decisions APIs
//! and Codex's model catalog, over eremite's engine, for one model or several
//! in one process.
//!
//! - The engine (`eremite_core::engine::runtime`, wrapped by `engine.rs`) runs the models. It owns
//!   the stop on SIGINT or SIGTERM.
//! - The worker (worker.rs) runs every model's requests on the engine thread.
//! - The state cache (state_cache.rs) keeps every model's states between
//!   requests.
//! - Each model family's chat format (chat/) renders its requests and reads its
//!   replies.
//! - A decision model's prompt (decision/) renders its questions and reads its
//!   answers.
//! - With the setting tui, the terminal UI (ui/) shows the server's status, its
//!   requests, its memory and its log on stderr's terminal instead of the log.
//!
//! The settings file and the models file beside it (config.rs) hold every
//! setting. The command line names only the settings file.

use eremite_server::{
    audio, chat, codex, config, control, decision, engine, http, image, status, ui, video, worker,
};

use std::net::{Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::process::exit;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Body;
use axum::extract::{ConnectInfo, Path, RawQuery, Request, State};
use axum::http::{HeaderMap, StatusCode, Uri, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use clap::Parser;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use eremite_core::view::session::{SessionText, split_session_text};
use eremite_server::chat::{Api, Family, deepseek, inkling2, qwen4};
use eremite_server::decision::d1;

/// The fewest characters that the API key has.
/// The reason for this value is unknown.
const MIN_KEY_CHARS: usize = 16;
/// The most characters that the API key has.
/// The reason for this value is unknown.
const MAX_KEY_CHARS: usize = 256;

/// eremite-server serves the models that its models file lists, over the
/// OpenAI and Codex APIs, with the settings of its settings file beside it.
#[derive(Parser)]
struct Arguments {
    /// The settings file in JSON, with the models that the server serves in
    /// models.json beside it [default: ~/.eremite/server.json]
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,
}

/// Prints `message` and ends the process with status 1.
fn die(message: &str) -> ! {
    eprintln!("eremite-server: {message}");
    exit(1)
}

/// A served model: its names, its context, its tokenizer, its family's chat
/// format, and its entry in the settings file.
struct Served {
    /// The name that requests give in `model`.
    id: String,
    /// The name that the model lists show.
    name: String,
    /// The number of tokens in the model's context.
    ctx: usize,
    /// The model's tokenizer.
    tokenizer: engine::Tokenizer,
    /// The model's chat format, with the model's defaults.
    format: Format,
    /// The checkpoint's folder, as the model's entry gives it.
    folder: String,
    /// The keys that the model's entry takes.
    setting_keys: Vec<&'static str>,
    /// The most draft-head proposals per pass that the model family supports.
    max_drafts: usize,
}

/// A model family's format, with a served model's defaults.
enum Format {
    /// DeepSeek V4.1's format (chat/deepseek.rs).
    DeepSeek(deepseek::Defaults),
    /// Inkling-2-Mini's format (chat/inkling2.rs).
    Inkling2(inkling2::Defaults),
    /// Qwen4-35B-A3B's format (chat/qwen4.rs).
    Qwen4(qwen4::Defaults),
    /// d1's prompt (decision/d1.rs), with the checkpoint's d1 settings. A d1
    /// model is a decision model: it answers questions and generates no text.
    D1(d1::Checkpoint),
    /// MiniMax-H3-Image: text-to-image generation and multi-reference editing,
    /// with the input and output limits reported by the opened engine model.
    MinimaxH3Image(engine::ImageLimits),
    /// MiniMax-H3 Video: audio-video generation (T2VA, FL2VA and REF2VA), with
    /// the input and output limits reported by the opened engine model.
    MinimaxH3Video(engine::VideoLimits),
    /// NVIDIA Nemotron-3.5-Transcribe: audio transcription and English
    /// translation over POST /v1/audio/transcriptions and
    /// POST /v1/audio/translations, with optional CTC word timestamp alignment.
    NemotronTranscribe {
        /// True when `model-ctc-bf16.safetensors` is present in the checkpoint.
        can_align_audio: bool,
    },
}

/// What the HTTP handlers share.
struct Shared {
    /// The API key's SHA-256 digest.
    key: [u8; 32],
    /// When the server started, in seconds since the Unix epoch.
    started: u64,
    /// The number of chat requests that arrived. The log names each request by
    /// its number.
    arrivals: AtomicU64,
    /// The served models, in their configured order.
    models: Vec<Served>,
    /// Codex's web tool (POST /v1/alpha/search).
    search: codex::search::Service,
    /// OpenAI Videos API job store and MP4 directory.
    videos: video::VideoStore,
    /// The limits on connections and requests.
    limits: http::Limits,
    /// The time between the comment lines of a streamed response that waits for
    /// its first event.
    keepalive: Duration,
    /// The seconds that the desktop app's figures and charts span, from the
    /// terminal UI's settings.
    windows: ui::samples::Windows,
}

/// Returns whether `model` generates text: whether it answers the chat
/// endpoints.
fn generates_text(model: &Served) -> bool {
    matches!(
        model.format,
        Format::DeepSeek(_) | Format::Inkling2(_) | Format::Qwen4(_)
    )
}

/// Returns whether `model` is a decision model: whether it answers POST
/// /v1/decisions.
fn makes_decisions(model: &Served) -> bool {
    matches!(model.format, Format::D1(_))
}

/// Returns whether `model` is an image model: whether it answers POST
/// /v1/images/generations and POST /v1/images/edits.
fn generates_images(model: &Served) -> bool {
    matches!(model.format, Format::MinimaxH3Image(_))
}

/// Returns whether `model` is a video model: whether it answers POST
/// /v1/videos.
fn generates_videos(model: &Served) -> bool {
    matches!(model.format, Format::MinimaxH3Video(_))
}

/// Returns whether `model` is an audio transcription model: whether it answers
/// POST /v1/audio/transcriptions and POST /v1/audio/translations.
fn transcribes_audio(model: &Served) -> bool {
    matches!(model.format, Format::NemotronTranscribe { .. })
}

/// Model id hardcoded by Codex's `image_gen` tool when calling image endpoints.
const CODEX_IMAGE_MODEL_ALIAS: &str = "gpt-image-2";

/// Error returned while reading or matching a request's `model` field.
#[derive(Debug, PartialEq, Eq)]
enum ModelLookupError {
    /// The request body was not a valid JSON object or `model` was not a string.
    BadRequest(String),
    /// The request omitted `model` or named a model that is not served.
    NotFound(String),
}

/// Selects the index of the served model matching `name` from
/// `(id, answers_endpoint)` pairs. Only an exact ASCII case-insensitive match
/// succeeds, except `gpt-image-2` on image endpoints when one image model is
/// served.
fn select_model_index(
    models: &[(&str, bool)],
    name: Option<&str>,
    allow_codex_image_alias: bool,
) -> Result<usize, String> {
    if let Some(name) = name {
        if let Some(index) = models
            .iter()
            .position(|(id, _)| name.eq_ignore_ascii_case(id))
        {
            return Ok(index);
        }
        if allow_codex_image_alias && name.eq_ignore_ascii_case(CODEX_IMAGE_MODEL_ALIAS) {
            let answering: Vec<usize> =
                (0..models.len()).filter(|&index| models[index].1).collect();
            if let [index] = answering[..] {
                return Ok(index);
            }
        }
    }
    let known: Vec<&str> = models.iter().map(|(id, _)| *id).collect();
    Err(match name {
        Some(name) => format!(
            "no model {name:?} here; the models are {}",
            known.join(", ")
        ),
        None => format!(
            "the request names no model; the models are {}",
            known.join(", ")
        ),
    })
}

/// Finds the index of the served model named `name` (ASCII case-insensitively),
/// allowing Codex's `gpt-image-2` alias on image endpoints when a single image
/// model is served. Refuses omitted or unknown names with an error message.
fn find_model_index_by_name(
    shared: &Shared,
    name: Option<&str>,
    answers: fn(&Served) -> bool,
) -> Result<usize, String> {
    let entries: Vec<(&str, bool)> = shared
        .models
        .iter()
        .map(|model| (model.id.as_str(), answers(model)))
        .collect();
    let allow_codex_image_alias =
        std::ptr::fn_addr_eq(answers, generates_images as fn(&Served) -> bool);
    select_model_index(&entries, name, allow_codex_image_alias)
}

/// Reads an optional string `model` field from a JSON object request body.
fn extract_json_model_name(body: &[u8]) -> Result<Option<String>, String> {
    let value: Value =
        serde_json::from_slice(body).map_err(|error| format!("invalid JSON body: {error}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "request body must be a JSON object".to_string())?;
    match object.get("model") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(name)) => Ok(Some(name.clone())),
        Some(_) => Err("model must be a string".to_string()),
    }
}

/// Finds the index of the model that the request's JSON `body` names, in any
/// case.
fn find_model_index(
    shared: &Shared,
    body: &[u8],
    answers: fn(&Served) -> bool,
) -> Result<usize, ModelLookupError> {
    let name = extract_json_model_name(body).map_err(ModelLookupError::BadRequest)?;
    find_model_index_by_name(shared, name.as_deref(), answers).map_err(ModelLookupError::NotFound)
}

/// The handlers' state: what they share.
type App = State<Arc<Shared>>;

/// Lets a request through when it carries the API key, as Authorization: Bearer
/// KEY or x-api-key: KEY. GET /health needs no key. It compares the digests in
/// constant time, so the time taken tells nothing about the key. It answers any
/// other request with 401.
async fn authorize(
    State(shared): App,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    request: Request,
    next: Next,
) -> Response {
    /// The scheme at the start of an Authorization header that carries the key.
    const BEARER: &str = "bearer ";
    if matches!(request.uri().path(), "/health" | "/v1/health") {
        return next.run(request).await;
    }
    let headers: &HeaderMap = request.headers();
    let key = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| {
            value
                .get(..BEARER.len())
                .filter(|scheme| scheme.eq_ignore_ascii_case(BEARER))
                .map(|_| value[BEARER.len()..].trim_start())
        })
        .or_else(|| {
            headers
                .get("x-api-key")
                .and_then(|value| value.to_str().ok())
        });
    let given: [u8; 32] = Sha256::digest(key.unwrap_or_default().as_bytes()).into();
    let same = given
        .iter()
        .zip(shared.key.iter())
        .fold(0u8, |difference, (left, right)| difference | (left ^ right))
        == 0;
    if key.is_some() && same {
        return next.run(request).await;
    }
    engine::log(&format!(
        "{}: 401: {} {} with {}",
        peer.ip(),
        request.method(),
        request.uri().path(),
        if key.is_some() {
            "a wrong API key"
        } else {
            "no API key"
        }
    ));
    chat::build_error_response(
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        "a valid API key is required (Authorization: Bearer KEY)",
    )
}

/// Builds a 200 response with the JSON text `body`.
fn build_json_response(body: String) -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/json")],
        body,
    )
        .into_response()
}

/// Answers GET /health: the server is up.
async fn report_health() -> Response {
    build_json_response(r#"{"status": "ok"}"#.into())
}

/// Builds the response of a control request from its `result`: the HTTP status
/// and the control's status, or the control's error.
fn build_control_response(result: Result<(u16, Value), control::Error>) -> Response {
    let (status, body) = match result {
        Ok((status, body)) => (status, body),
        Err(error) => (
            error.http_status,
            json!({"error": {
                "type":"control_error", "code":error.code, "message":error.message,
            }}),
        ),
    };
    (
        StatusCode::from_u16(status).unwrap(),
        [(header::CONTENT_TYPE, "application/json")],
        body.to_string(),
    )
        .into_response()
}

/// Answers GET /v1/control with the control's status.
async fn report_control_status() -> Response {
    build_json_response(worker::build_control_status_json().to_string())
}

/// Answers POST /v1/control/yield: starts a yield of the memory that `body`
/// asks for.
async fn request_yield(body: axum::body::Bytes) -> Response {
    let request = match serde_json::from_slice::<control::YieldRequest>(&body) {
        Ok(request) => request,
        Err(error) => {
            return chat::build_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &error.to_string(),
            );
        }
    };
    build_control_response(worker::start_yield(request))
}

/// Answers POST /v1/control/stop: asks the server to stop, as SIGINT does,
/// and answers 202 at once. The server then saves its idle states and ends.
async fn request_server_stop() -> Response {
    engine::log("http: a client asked the server to stop");
    worker::request_stop();
    let answer = json!({"object": "server.stop"});
    (
        StatusCode::ACCEPTED,
        [(header::CONTENT_TYPE, "application/json")],
        answer.to_string(),
    )
        .into_response()
}

/// Answers POST /v1/control/resume: starts the resume that `body` names.
async fn request_resume(body: axum::body::Bytes) -> Response {
    let request = match serde_json::from_slice::<control::ResumeRequest>(&body) {
        Ok(request) => request,
        Err(error) => {
            return chat::build_error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &error.to_string(),
            );
        }
    };
    build_control_response(worker::start_resume(request))
}

/// Builds `model`'s object as GET /v1/models lists it: OpenAI's fields, the
/// context's length as servers commonly add it, and for a model that generates
/// text, the most tokens of its output.
fn build_model_object(shared: &Shared, model: &Served) -> Value {
    let mut object = json!({
        "id": model.id, "object": "model", "created": shared.started, "owned_by": "eremite",
        "name": model.name, "context_length": model.ctx, "max_model_len": model.ctx,
    });
    if matches!(
        model.format,
        Format::DeepSeek(_) | Format::Inkling2(_) | Format::Qwen4(_)
    ) {
        object["max_output_tokens"] = (model.ctx as i64).min(chat::DEFAULT_MAX_TOKENS).into();
    }
    object
}

/// Answers GET /v1/models with the served models' objects.
async fn list_served_models(State(shared): App) -> Response {
    let data: Vec<Value> = shared
        .models
        .iter()
        .map(|model| build_model_object(&shared, model))
        .collect();
    build_json_response(json!({"object": "list", "data": data}).to_string())
}

/// Answers GET /v1/codex/models with Codex's model catalog (codex/mod.rs) of
/// the served text models that answer the Responses API.
async fn list_codex_models(State(shared): App) -> Response {
    let models = shared
        .models
        .iter()
        .filter_map(|model| match &model.format {
            Format::DeepSeek(defaults) => Some(codex::CatalogModel {
                model_id: &model.id,
                display_name: &model.name,
                context_window: model.ctx,
                reasoning: codex::CatalogReasoning::DeepSeek(defaults.is_thinking_on),
            }),
            Format::Inkling2(defaults) => Some(codex::CatalogModel {
                model_id: &model.id,
                display_name: &model.name,
                context_window: model.ctx,
                reasoning: codex::CatalogReasoning::Inkling2(defaults.effort),
            }),
            Format::Qwen4(defaults) => Some(codex::CatalogModel {
                model_id: &model.id,
                display_name: &model.name,
                context_window: model.ctx,
                reasoning: codex::CatalogReasoning::Qwen4(defaults.effort),
            }),
            Format::D1(_)
            | Format::MinimaxH3Image(_)
            | Format::MinimaxH3Video(_)
            | Format::NemotronTranscribe { .. } => None,
        });
    build_json_response(codex::build_catalog(models).to_string())
}

/// Answers POST /v1/alpha/search: runs the commands of Codex's web tool
/// (codex/search.rs). Each command's result, or why it failed, is text in
/// `output`. A successful query also returns its sources in `results`.
async fn answer_search(
    State(shared): App,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let peer = peer.ip().to_string();
    let body = match http::read_body(body, shared.limits).await {
        Ok(body) => body,
        Err(error) => return refuse_request(&peer, error),
    };
    let request = match codex::search::SearchRequest::from_http(&body, &headers) {
        Ok(request) => request,
        Err(error) => {
            return refuse_request(
                &peer,
                chat::Error::new_bad_request(format!("not a search request: {error}")),
            );
        }
    };
    let answer = match shared.search.answer_call(request).await {
        Ok(answer) => answer,
        Err(error) => return refuse_request(&peer, error),
    };
    build_json_response(serde_json::to_string(&answer).expect("serialize the search answer"))
}

/// Returns what `format`'s model does, as GET /v1/status names it.
fn find_model_kind(format: &Format) -> status::ModelKind {
    match format {
        Format::DeepSeek(_) | Format::Inkling2(_) | Format::Qwen4(_) => status::ModelKind::Chat,
        Format::D1(_) => status::ModelKind::Decision,
        Format::MinimaxH3Image(_) => status::ModelKind::Image,
        Format::MinimaxH3Video(_) => status::ModelKind::Video,
        Format::NemotronTranscribe { .. } => status::ModelKind::Transcription,
    }
}

/// Answers GET /v1/log with the server's newest log lines. `query` may give
/// after=N, which leaves out the first N lines logged since the start.
async fn report_log(State(shared): App, RawQuery(query): RawQuery) -> Response {
    let seen = query.as_deref().and_then(find_after).unwrap_or(0);
    let (lines, logged) = ui::log::copy_lines_after(seen);
    let ids: Vec<&str> = shared
        .models
        .iter()
        .map(|model| model.id.as_str())
        .collect();
    build_json_response(ui::log::build_log_json(&lines, logged, &ids).to_string())
}

/// Returns the number that `query`, the query of a URL, gives after "after=".
fn find_after(query: &str) -> Option<u64> {
    query
        .split('&')
        .find_map(|pair| pair.strip_prefix("after=")?.parse().ok())
}

/// Answers GET /v1/status with every served model's object, its kind, its
/// checkpoint's folder, the keys that its entry takes and its live status,
/// the control's status, and the windows that the desktop app's figures and
/// charts span.
async fn report_server_status(State(shared): App) -> Response {
    worker::refresh_status().await;
    let models = shared
        .models
        .iter()
        .enumerate()
        .map(|(index, model)| {
            let mut object = build_model_object(&shared, model);
            object["kind"] = find_model_kind(&model.format).name().into();
            object["folder"] = model.folder.clone().into();
            object["settings"] = model.setting_keys.clone().into();
            object["max_drafts"] = model.max_drafts.into();
            object["status"] = worker::build_model_status_json(index);
            object
        })
        .collect();
    let answer = status::build_server_status(
        shared.started,
        &shared.windows,
        worker::build_control_status_json(),
        models,
    );
    build_json_response(answer.to_string())
}

/// Answers GET /v1/models/{id} with the model's object and its live status
/// under "status". The status shows what the model is doing, its requests, its
/// state cache, its counters, its expert cache and the process's memory.
async fn report_model_status(State(shared): App, Path(id): Path<String>) -> Response {
    let Some(index) = shared
        .models
        .iter()
        .position(|model| id.eq_ignore_ascii_case(&model.id))
    else {
        return chat::build_error_response(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            &format!("no model {id:?} here"),
        );
    };
    let mut object = build_model_object(&shared, &shared.models[index]);
    worker::refresh_status().await;
    object["status"] = worker::build_model_status_json(index);
    build_json_response(object.to_string())
}

/// Returns the index of the served model named `id`, if one is.
fn find_served_model(shared: &Shared, id: &str) -> Option<usize> {
    shared
        .models
        .iter()
        .position(|model| id.eq_ignore_ascii_case(&model.id))
}

/// Builds the response that says that no model named `id` is here.
fn refuse_unknown_model(id: &str) -> Response {
    chat::build_error_response(
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        &format!("no model {id:?} here"),
    )
}

/// Returns the role whose message a special token of `format`'s chat starts.
/// A model without chat turns has no roles.
fn find_role_lookup(format: &Format) -> fn(&str) -> Option<&'static str> {
    match format {
        Format::DeepSeek(_) => deepseek::find_role_of_token,
        Format::Inkling2(_) => inkling2::find_role_of_token,
        Format::Qwen4(_) => qwen4::find_role_of_token,
        Format::D1(_)
        | Format::MinimaxH3Image(_)
        | Format::MinimaxH3Video(_)
        | Format::NemotronTranscribe { .. } => |_| None,
    }
}

/// Builds the HTTP error response when a session transcript lookup finds no
/// session (404) or is temporarily blocked by a long worker operation or
/// shutdown (503).
fn build_session_lookup_error(
    id: &str,
    session: u64,
    error: Option<worker::SessionTokensError>,
) -> Response {
    match error {
        None => chat::build_error_response(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            &format!("no session {session} of {id:?} here"),
        ),
        Some(worker::SessionTokensError::Unavailable) => chat::build_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            &format!(
                "session {session} of {id:?} is temporarily unavailable while the model is busy"
            ),
        ),
    }
}

/// Answers GET /v1/models/{id}/sessions/{session} with the session's text, as
/// its state holds it: its messages, each from the special token that starts
/// its role, with the token positions that it spans, its text, and every other
/// special token as a tag. Answers 404 for an unknown model or absent session,
/// and 503 when a long worker operation or shutdown prevents reading state.
async fn report_session_text(
    State(shared): App,
    Path((id, session)): Path<(String, u64)>,
) -> Response {
    let Some(index) = find_served_model(&shared, &id) else {
        return refuse_unknown_model(&id);
    };
    let tokens = match worker::fetch_session_tokens(index, session).await {
        Ok(Some(tokens)) => tokens,
        Ok(None) => return build_session_lookup_error(&id, session, None),
        Err(error) => return build_session_lookup_error(&id, session, Some(error)),
    };
    let model = &shared.models[index];
    let tokenizer = model.tokenizer;
    let token_text = |token| (tokenizer.token_bytes(token), tokenizer.is_added(token));
    let text = SessionText {
        session,
        tokens: tokens.len() as u64,
        context_length: model.ctx as u64,
        messages: split_session_text(&tokens, token_text, find_role_lookup(&model.format)),
    };
    build_json_response(serde_json::to_string(&text).expect("serialize the session's text"))
}

/// Answers DELETE /v1/models/{id}/sessions/{session}: asks the worker to
/// delete the session's state, and answers 202. The worker deletes it from
/// memory, without saving it to the SSD, while memory keeps it; else it
/// deletes the session's saved state on the SSD. It deletes no state that a
/// request runs in, and logs what it did.
async fn delete_session_state(
    State(shared): App,
    Path((id, session)): Path<(String, u64)>,
) -> Response {
    let Some(index) = find_served_model(&shared, &id) else {
        return refuse_unknown_model(&id);
    };
    worker::ask_to_change_session_state(index, session, worker::StateChange::Delete);
    let answer = json!({"object": "session.deletion", "model": shared.models[index].id,
        "session": session});
    (
        StatusCode::ACCEPTED,
        [(header::CONTENT_TYPE, "application/json")],
        answer.to_string(),
    )
        .into_response()
}

/// Answers POST /v1/models/{id}/sessions/{session}/unload: asks the worker to
/// save the session's state to the SSD, then delete it from memory, and
/// answers 202. The worker unloads no state that a request runs in. It keeps a
/// state in memory when the SSD does not save it, and logs what it did.
async fn unload_session_state(
    State(shared): App,
    Path((id, session)): Path<(String, u64)>,
) -> Response {
    let Some(index) = find_served_model(&shared, &id) else {
        return refuse_unknown_model(&id);
    };
    worker::ask_to_change_session_state(index, session, worker::StateChange::Unload);
    let answer = json!({"object": "session.unload", "model": shared.models[index].id,
        "session": session});
    (
        StatusCode::ACCEPTED,
        [(header::CONTENT_TYPE, "application/json")],
        answer.to_string(),
    )
        .into_response()
}

/// Logs `error` from `peer`, which ends a request before its response starts,
/// and builds the error's response.
fn refuse_request(peer: &str, error: chat::Error) -> Response {
    engine::log(&format!(
        "{peer}: {}: {}",
        error.status.as_u16(),
        error.message
    ));
    let error_type = match error.status {
        StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
        StatusCode::BAD_REQUEST | StatusCode::REQUEST_TIMEOUT | StatusCode::PAYLOAD_TOO_LARGE => {
            "invalid_request_error"
        }
        _ => "server_error",
    };
    chat::build_error_response(error.status, error_type, &error.message)
}

/// Submits `request` to the worker. Returns its cancel guard and the receiver
/// of its events, or a 429 error when the worker is busy or stopping.
fn submit_request(
    request: worker::Request,
) -> Result<
    (
        worker::CancelGuard,
        tokio::sync::mpsc::UnboundedReceiver<worker::Event>,
    ),
    chat::Error,
> {
    worker::submit(request).map_err(convert_submit_error)
}

/// Converts the worker's refusal to queue a request into a 429 error.
fn convert_submit_error(error: worker::SubmitError) -> chat::Error {
    match error {
        worker::SubmitError::Busy(message) => chat::Error {
            status: StatusCode::TOO_MANY_REQUESTS,
            message,
        },
    }
}

/// Answers POST /v1/decisions: a decision model answers the request's
/// questions about its input (decision/). It reads the request, plans the
/// model's passes and runs them on the worker. It answers once the last pass
/// has run, with each question's answer.
async fn answer_decisions(
    State(shared): App,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    body: Body,
) -> Response {
    let peer = peer.ip().to_string();
    let body = match http::read_body(body, shared.limits).await {
        Ok(body) => body,
        Err(error) => return refuse_request(&peer, error),
    };
    let arrival = shared.arrivals.fetch_add(1, Ordering::Relaxed) + 1;
    engine::log(&format!(
        "http {arrival}: arrived from {peer}, {} body bytes",
        body.len()
    ));
    let index = match find_model_index(&shared, &body, makes_decisions) {
        Ok(index) => index,
        Err(ModelLookupError::BadRequest(message)) => {
            return refuse_request(&peer, chat::Error::new_bad_request(message));
        }
        Err(ModelLookupError::NotFound(message)) => {
            return chat::build_error_response(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                &message,
            );
        }
    };
    // Rendering and tokenization take a while for long inputs.
    let (from, handlers) = (peer.clone(), shared.clone());
    let queued = tokio::task::spawn_blocking(move || {
        let model = &handlers.models[index];
        let Format::D1(checkpoint) = &model.format else {
            let reason = match &model.format {
                Format::DeepSeek(_) | Format::Inkling2(_) | Format::Qwen4(_) => {
                    format!("{} generates text: it makes no decisions", model.id)
                }
                Format::MinimaxH3Image(_) => {
                    format!("{} is an image model: it makes no decisions", model.id)
                }
                Format::MinimaxH3Video(_) => {
                    format!("{} is a video model: it makes no decisions", model.id)
                }
                Format::NemotronTranscribe { .. } => {
                    format!(
                        "{} is an audio transcription model: it makes no decisions",
                        model.id
                    )
                }
                Format::D1(_) => unreachable!(),
            };
            return Err(chat::Error::new_bad_request(reason));
        };
        let mut request = decision::api::read_request(&body)?;
        let mut plan = d1::plan(
            checkpoint,
            model.tokenizer,
            request.state.as_ref(),
            request.images.len(),
            &request.questions,
        )
        .map_err(chat::Error::new_bad_request)?;
        let passes = std::mem::take(&mut plan.passes);
        let media = std::mem::take(&mut request.images);
        let note = format!(
            "http {arrival} from {from}: {} questions in {} passes, {} images",
            request.questions.len(),
            passes.len(),
            media.len()
        );
        let (cancel, events) = worker::submit_decision(worker::DecisionRequest {
            model_index: index,
            passes,
            media,
            note,
        })
        .map_err(convert_submit_error)?;
        Ok((request, plan, cancel, events))
    })
    .await;
    // The guard cancels the decision when the client goes away.
    let (request, plan, _cancel, mut events) = match queued {
        Ok(Ok(queued)) => queued,
        Ok(Err(error)) => return refuse_request(&peer, error),
        Err(error) => {
            return chat::build_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                &error.to_string(),
            );
        }
    };
    match events.recv().await {
        Some(worker::Event::Decided { logits, tokens }) => {
            let answers = request.build_answers(&plan.read_probabilities(&logits));
            let id = &shared.models[index].id;
            build_json_response(decision::api::build_response(id, answers, tokens).to_string())
        }
        Some(worker::Event::Refused(message)) => {
            refuse_request(&peer, chat::Error::new_bad_request(message))
        }
        Some(worker::Event::Failed(message)) => {
            chat::build_error_response(StatusCode::SERVICE_UNAVAILABLE, "server_error", &message)
        }
        _ => chat::build_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "the server is stopping",
        ),
    }
}

/// Answers POST /v1/chat/completions.
async fn answer_chat_completions(
    State(shared): App,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    body: Body,
) -> Response {
    answer_generation(shared, peer, body, Api::ChatCompletions).await
}

/// Answers POST /v1/responses.
async fn answer_responses(
    State(shared): App,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    body: Body,
) -> Response {
    answer_generation(shared, peer, body, Api::Responses).await
}

/// Answers a generation request of either API from `peer`. It reads the
/// request's `body` and finds its model. It renders and queues the request. It
/// answers as a stream or as one response.
async fn answer_generation(
    shared: Arc<Shared>,
    peer: SocketAddr,
    body: Body,
    api: Api,
) -> Response {
    let peer = peer.ip().to_string();
    let body = match http::read_body(body, shared.limits).await {
        Ok(body) => body,
        Err(error) => return refuse_request(&peer, error),
    };
    let arrival = shared.arrivals.fetch_add(1, Ordering::Relaxed) + 1;
    engine::log(&format!(
        "http {arrival}: arrived from {peer}, {} body bytes",
        body.len()
    ));
    let index = match find_model_index(&shared, &body, generates_text) {
        Ok(index) => index,
        Err(ModelLookupError::BadRequest(message)) => {
            return refuse_request(&peer, chat::Error::new_bad_request(message));
        }
        Err(ModelLookupError::NotFound(message)) => {
            return chat::build_error_response(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                &message,
            );
        }
    };
    // Rendering and tokenization take a while for long prompts.
    let (from, handlers) = (peer.clone(), shared.clone());
    let queued = tokio::task::spawn_blocking(move || match &handlers.models[index].format {
        Format::DeepSeek(defaults) => {
            use eremite_server::chat::{ChatFormat, PreparedChatRequest};
            let prepared = defaults.prepare(&body, handlers.models[index].tokenizer, api)?;
            let note = chat::format_arrival_note(api, arrival, &from, &prepared);
            let (cancel, events) = submit_request(prepared.to_worker_request(index, note)?)?;
            Ok::<_, chat::Error>((Prepared::DeepSeek(Box::new(prepared)), cancel, events))
        }
        Format::Inkling2(defaults) => {
            use eremite_server::chat::{ChatFormat, PreparedChatRequest};
            let prepared = defaults.prepare(&body, handlers.models[index].tokenizer, api)?;
            let note = chat::format_arrival_note(api, arrival, &from, &prepared);
            let (cancel, events) = submit_request(prepared.to_worker_request(index, note)?)?;
            Ok::<_, chat::Error>((Prepared::Inkling2(Box::new(prepared)), cancel, events))
        }
        Format::Qwen4(defaults) => {
            use eremite_server::chat::{ChatFormat, PreparedChatRequest};
            let prepared = defaults.prepare(&body, handlers.models[index].tokenizer, api)?;
            let note = chat::format_arrival_note(api, arrival, &from, &prepared);
            let (cancel, events) = submit_request(prepared.to_worker_request(index, note)?)?;
            Ok::<_, chat::Error>((Prepared::Qwen4(Box::new(prepared)), cancel, events))
        }
        Format::D1(_) => Err(chat::Error::new_bad_request(format!(
            "{} is a decision model: it answers questions and generates no text",
            handlers.models[index].id
        ))),
        Format::MinimaxH3Image(_) => Err(chat::Error::new_bad_request(format!(
            "{} is an image model: it generates images and generates no text",
            handlers.models[index].id
        ))),
        Format::MinimaxH3Video(_) => Err(chat::Error::new_bad_request(format!(
            "{} is a video model: it generates videos and generates no text",
            handlers.models[index].id
        ))),
        Format::NemotronTranscribe { .. } => Err(chat::Error::new_bad_request(format!(
            "{} is an audio transcription model: use /v1/audio/transcriptions or /v1/audio/translations",
            handlers.models[index].id
        ))),
    })
    .await;
    match queued {
        Ok(Ok((Prepared::DeepSeek(prepared), cancel, events))) => {
            if prepared.is_streamed {
                deepseek::stream_response(*prepared, cancel, events, shared.keepalive)
            } else {
                deepseek::collect_response(*prepared, cancel, events).await
            }
        }
        Ok(Ok((Prepared::Inkling2(prepared), cancel, events))) => {
            if prepared.is_streamed {
                inkling2::stream_response(*prepared, cancel, events, shared.keepalive)
            } else {
                inkling2::collect_response(*prepared, cancel, events).await
            }
        }
        Ok(Ok((Prepared::Qwen4(prepared), cancel, events))) => {
            if prepared.is_streamed {
                qwen4::stream_response(*prepared, cancel, events, shared.keepalive)
            } else {
                qwen4::collect_response(*prepared, cancel, events).await
            }
        }
        Ok(Err(error)) => refuse_request(&peer, error),
        Err(error) => chat::build_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            &error.to_string(),
        ),
    }
}

/// A request that its family's chat format prepared for the worker.
enum Prepared {
    /// A request in DeepSeek V4.1's format.
    DeepSeek(Box<deepseek::PreparedRequest>),
    /// A request in Inkling-2-Mini's format.
    Inkling2(Box<inkling2::PreparedRequest>),
    /// A request in Qwen4-35B-A3B's format.
    Qwen4(Box<qwen4::PreparedRequest>),
}

/// Finds the served image model named `name` (or Codex's `gpt-image-2` alias
/// when one image model is served) and returns its index and engine-reported
/// limits, or an HTTP status and message.
fn resolve_image_model(
    shared: &Shared,
    name: Option<&str>,
) -> Result<(usize, engine::ImageLimits), (StatusCode, String)> {
    let index = find_model_index_by_name(shared, name, generates_images)
        .map_err(|message| (StatusCode::NOT_FOUND, message))?;
    let model = &shared.models[index];
    let Format::MinimaxH3Image(limits) = model.format else {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("{} generates no images", model.id),
        ));
    };
    Ok((index, limits))
}

/// Converts a `resolve_image_model` failure into an OpenAI-format HTTP error.
fn refuse_image_model(peer: &str, status: StatusCode, message: String) -> Response {
    if status == StatusCode::BAD_REQUEST {
        refuse_request(peer, chat::Error::new_bad_request(message))
    } else {
        chat::build_error_response(status, "invalid_request_error", &message)
    }
}

/// Answers POST /v1/images/generations: finds the target image model, validates
/// the JSON text-to-image request against that model's limits, submits it to
/// the worker, and returns `data[i].b64_json`.
async fn answer_image_generations(
    State(shared): App,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    body: Body,
) -> Response {
    let peer = peer.ip().to_string();
    let body = match http::read_body(body, shared.limits).await {
        Ok(body) => body,
        Err(error) => return refuse_request(&peer, error),
    };
    let arrival = shared.arrivals.fetch_add(1, Ordering::Relaxed) + 1;
    engine::log(&format!(
        "http {arrival}: arrived from {peer}, {} body bytes",
        body.len()
    ));
    let index = match find_model_index(&shared, &body, generates_images) {
        Ok(index) => index,
        Err(ModelLookupError::BadRequest(message)) => {
            return refuse_image_model(&peer, StatusCode::BAD_REQUEST, message);
        }
        Err(ModelLookupError::NotFound(message)) => {
            return refuse_image_model(&peer, StatusCode::NOT_FOUND, message);
        }
    };
    let model = &shared.models[index];
    let Format::MinimaxH3Image(limits) = model.format else {
        return refuse_image_model(
            &peer,
            StatusCode::BAD_REQUEST,
            format!("{} generates no images", model.id),
        );
    };
    let parsed = match image::parse_generation_request(&body, &limits) {
        Ok(parsed) => parsed,
        Err(error) => return refuse_request(&peer, error),
    };
    run_image_request(
        index,
        arrival,
        peer,
        parsed,
        image::ImageEndpoint::Generations,
    )
    .await
}

/// Answers POST /v1/images/edits: parses the JSON or multipart/form-data body,
/// finds the target image model, validates the body against that model's
/// limits, submits it to the worker, and returns `data[i].b64_json`.
async fn answer_image_edits(
    State(shared): App,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let peer = peer.ip().to_string();
    let edit_limits = http::Limits {
        max_body_bytes: image::MAX_EDIT_BODY_BYTES,
        ..shared.limits
    };
    let body = match http::read_body(body, edit_limits).await {
        Ok(body) => body,
        Err(error) => return refuse_request(&peer, error),
    };
    let arrival = shared.arrivals.fetch_add(1, Ordering::Relaxed) + 1;
    engine::log(&format!(
        "http {arrival}: arrived from {peer}, {} body bytes",
        body.len()
    ));
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok());
    let edit = match image::parse_edit_body(content_type, &body) {
        Ok(edit) => edit,
        Err(error) => return refuse_request(&peer, error),
    };
    let (index, limits) = match resolve_image_model(&shared, edit.model()) {
        Ok(pair) => pair,
        Err((status, message)) => return refuse_image_model(&peer, status, message),
    };
    let parsed = match edit.validate(&limits) {
        Ok(parsed) => parsed,
        Err(error) => return refuse_request(&peer, error),
    };
    run_image_request(index, arrival, peer, parsed, image::ImageEndpoint::Edits).await
}

/// Queues the validated image request `parsed`, which came to `endpoint`, for
/// model `index`, and turns the worker's events into an OpenAI Images API
/// response: one JSON object, or server-sent events when it streams.
async fn run_image_request(
    index: usize,
    arrival: u64,
    peer: String,
    parsed: image::ParsedRequest,
    endpoint: image::ImageEndpoint,
) -> Response {
    let streamed = if parsed.stream {
        format!(", streamed with {} partial images", parsed.partial_images)
    } else {
        String::new()
    };
    let note = format!(
        "http {arrival} from {peer}: image {}, n={}, refs={}{streamed}",
        parsed.size,
        parsed.count,
        parsed.references.len()
    );
    let stream = image::ImageStream {
        endpoint,
        created_at: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
        format: parsed.format,
        background: parsed.background,
    };
    let streams = parsed.stream;
    let (cancel, events) = match worker::submit_image(worker::ImageRequest {
        model_index: index,
        prompt: parsed.prompt,
        size: parsed.size,
        count: parsed.count,
        seed: parsed.seed,
        min_generation_area: parsed.min_generation_area,
        format: parsed.format,
        quality: parsed.quality,
        background: parsed.background,
        // Partial images exist only in a stream.
        partial_images: if parsed.stream {
            parsed.partial_images
        } else {
            0
        },
        references: parsed.references,
        mask: parsed.mask,
        note,
    })
    .map_err(convert_submit_error)
    {
        Ok(pair) => pair,
        Err(error) => return refuse_request(&peer, error),
    };
    if streams {
        stream_image_events(&peer, stream, cancel, events).await
    } else {
        let response = collect_image_response(&peer, stream, events).await;
        drop(cancel);
        response
    }
}

/// Collects an image request's images from its `events` and answers with
/// one JSON object.
async fn collect_image_response(
    peer: &str,
    stream: image::ImageStream,
    mut events: tokio::sync::mpsc::UnboundedReceiver<worker::Event>,
) -> Response {
    let mut collector = image::ImageCollector::default();
    let end = loop {
        match events.recv().await {
            Some(event) => {
                if let Some(end) = collector.take(event) {
                    break end;
                }
            }
            None => break image::ImagesEnd::Stopped,
        }
    };
    match end {
        image::ImagesEnd::Done {
            images,
            width,
            height,
        } => {
            let response =
                image::build_response(&images, width, height, stream.format, stream.background);
            build_json_response(response.to_string())
        }
        image::ImagesEnd::Refused(message) => {
            refuse_request(peer, chat::Error::new_bad_request(message))
        }
        image::ImagesEnd::Failed(message) => {
            chat::build_error_response(StatusCode::SERVICE_UNAVAILABLE, "server_error", &message)
        }
        image::ImagesEnd::Stopped => chat::build_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "the server is stopping",
        ),
    }
}

/// Answers an image request with server-sent events: its partial images and
/// its images as they come. A refusal or failure before the first event gets
/// a plain error response instead. The body owns `cancel`, so the request
/// stops when the client leaves.
async fn stream_image_events(
    peer: &str,
    stream: image::ImageStream,
    cancel: worker::CancelGuard,
    mut events: tokio::sync::mpsc::UnboundedReceiver<worker::Event>,
) -> Response {
    let first = match events.recv().await {
        Some(event @ (worker::Event::PartialImage { .. } | worker::Event::Image { .. })) => event,
        Some(worker::Event::Refused(message)) => {
            return refuse_request(peer, chat::Error::new_bad_request(message));
        }
        Some(worker::Event::Failed(message)) => {
            return chat::build_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                &message,
            );
        }
        _ => {
            return chat::build_error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "server_error",
                "the server is stopping",
            );
        }
    };
    let body = async_stream::stream! {
        let _cancel = cancel;
        let mut next = Some(first);
        while let Some(event) = next {
            let (text, ends) = stream.format_worker_event(event);
            if let Some(text) = text {
                yield Ok::<String, std::io::Error>(text);
            }
            if ends {
                return;
            }
            next = events.recv().await;
        }
        // The worker dropped the request's events without a last event.
        yield Ok(image::ImageStream::format_error("server_error", "the server is stopping"));
    };
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(body))
        .expect("a valid response")
}

/// Finds the served video model named `name` and returns its index and
/// engine-reported limits, or an HTTP status and message.
fn resolve_video_model(
    shared: &Shared,
    name: Option<&str>,
) -> Result<(usize, engine::VideoLimits), (StatusCode, String)> {
    let index = find_model_index_by_name(shared, name, generates_videos)
        .map_err(|message| (StatusCode::NOT_FOUND, message))?;
    let model = &shared.models[index];
    let Format::MinimaxH3Video(limits) = model.format else {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("{} generates no videos", model.id),
        ));
    };
    Ok((index, limits))
}

/// Answers POST /v1/videos: parses JSON or multipart/form-data, selects the
/// target video model, validates against that model's limits, queues the job
/// on the worker, spawns a background collector, and returns the queued video
/// object immediately.
async fn answer_video_create(
    State(shared): App,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    let peer = peer.ip().to_string();
    let video_limits = http::Limits {
        max_body_bytes: video::MAX_VIDEO_BODY_BYTES,
        ..shared.limits
    };
    let body = match http::read_body(body, video_limits).await {
        Ok(body) => body,
        Err(error) => return refuse_request(&peer, error),
    };
    let arrival = shared.arrivals.fetch_add(1, Ordering::Relaxed) + 1;
    engine::log(&format!(
        "http {arrival}: arrived from {peer}, {} body bytes",
        body.len()
    ));
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok());
    let submission = match video::parse_create_body(content_type, &body) {
        Ok(submission) => submission,
        Err(error) => return refuse_request(&peer, error),
    };
    let (index, limits) = match resolve_video_model(&shared, submission.model()) {
        Ok(pair) => pair,
        Err((status, message)) => return refuse_image_model(&peer, status, message),
    };
    let parsed = match submission.validate(&limits) {
        Ok(parsed) => parsed,
        Err(error) => return refuse_request(&peer, error),
    };
    let id = shared.videos.next_id();
    let model_id = shared.models[index].id.clone();
    let prompt_copy = parsed.prompt.clone();
    let display_size = parsed.display_size.clone();
    let display_seconds = parsed.display_seconds.clone();
    let note =
        format!("http {arrival} from {peer}: video {id} ({display_size}, {display_seconds}s)");
    let (cancel, mut events) = match worker::submit_video(parsed.into_worker_request(index, note))
        .map_err(convert_submit_error)
    {
        Ok(pair) => pair,
        Err(error) => return refuse_request(&peer, error),
    };
    let job = shared.videos.insert_queued(
        id.clone(),
        model_id,
        index,
        prompt_copy,
        display_size,
        display_seconds,
        cancel,
    );
    let store = shared.videos.clone();
    tokio::spawn(async move {
        while let Some(event) = events.recv().await {
            match event {
                worker::Event::VideoStarted => store.mark_in_progress(&id),
                worker::Event::Video(output) => {
                    store.complete(&id, output);
                    return;
                }
                worker::Event::Refused(message) => {
                    store.fail(&id, "invalid_request_error", message);
                    return;
                }
                worker::Event::Failed(message) => {
                    store.fail(&id, "video_generation_failed", message);
                    return;
                }
                worker::Event::Done { reason } => {
                    let message = if reason == worker::FinishReason::Cancelled {
                        "video job cancelled"
                    } else {
                        "the server is stopping"
                    };
                    store.fail(&id, "cancelled", message.into());
                    return;
                }
                _ => {}
            }
        }
        store.fail(&id, "video_generation_failed", "worker stopped".into());
    });
    build_json_response(job.to_json().to_string())
}

/// Parses `key=value` pairs from a URL query string without percent-decoding
/// keys (keys in the Videos API are ASCII identifiers).
fn find_query_param<'a>(query: Option<&'a str>, name: &str) -> Option<&'a str> {
    query?.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        (k == name).then_some(v)
    })
}

/// Answers GET /v1/videos with a paginated list of video jobs.
async fn list_videos(State(shared): App, uri: Uri) -> Response {
    if shared.videos.has_in_progress() {
        worker::refresh_status().await;
    }
    let query = uri.query();
    let limit = match find_query_param(query, "limit") {
        None | Some("") => None,
        Some(raw) => match raw.parse::<usize>() {
            Ok(n) if n > 0 => Some(n),
            _ => {
                return chat::build_error_response(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    "limit must be a positive integer",
                );
            }
        },
    };
    let after = find_query_param(query, "after").filter(|s| !s.is_empty());
    let order = find_query_param(query, "order")
        .filter(|s| !s.is_empty())
        .unwrap_or("desc");
    if !order.eq_ignore_ascii_case("asc") && !order.eq_ignore_ascii_case("desc") {
        return chat::build_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "order must be \"asc\" or \"desc\"",
        );
    }
    let (jobs, has_more) = shared
        .videos
        .list(limit, after, order, worker::video_progress);
    let first_id = jobs.first().map(|j| j.id.clone());
    let last_id = jobs.last().map(|j| j.id.clone());
    let data: Vec<Value> = jobs.iter().map(video::VideoJob::to_json).collect();
    build_json_response(
        json!({
            "object": "list",
            "data": data,
            "first_id": first_id,
            "last_id": last_id,
            "has_more": has_more,
        })
        .to_string(),
    )
}

/// Answers GET /v1/videos/{id} with the job's current status and live progress.
async fn get_video(State(shared): App, Path(id): Path<String>) -> Response {
    let Some(initial) = shared.videos.get(&id, |_, _| None) else {
        return chat::build_error_response(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            &format!("no video {id:?}"),
        );
    };
    if initial.status == video::JobStatus::InProgress {
        worker::refresh_status().await;
    }
    let Some(job) = shared.videos.get(&id, worker::video_progress) else {
        return chat::build_error_response(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            &format!("no video {id:?}"),
        );
    };
    build_json_response(job.to_json().to_string())
}

/// Answers GET /v1/videos/{id}/content with the completed MP4 bytes.
async fn get_video_content(State(shared): App, Path(id): Path<String>, uri: Uri) -> Response {
    if let Some(variant) = find_query_param(uri.query(), "variant")
        && !variant.is_empty()
        && !variant.eq_ignore_ascii_case("video")
    {
        return chat::build_error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &format!("variant {variant:?} is not supported; use \"video\""),
        );
    }
    let Some(job) = shared.videos.get(&id, |_, _| None) else {
        return chat::build_error_response(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            &format!("no video {id:?}"),
        );
    };
    if job.status != video::JobStatus::Completed {
        return chat::build_error_response(
            StatusCode::CONFLICT,
            "invalid_request_error",
            &format!("video {id} is {}, not completed", job.status.as_str()),
        );
    }
    let Some(path) = job.content_path else {
        return chat::build_error_response(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            &format!("video {id} content is missing"),
        );
    };
    match tokio::task::spawn_blocking(move || video::read_regular_file_nofollow(&path)).await {
        Ok(Ok(bytes)) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "video/mp4")
            .header(
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{id}.mp4\""),
            )
            .body(Body::from(bytes))
            .expect("a valid response"),
        Ok(Err(error)) => chat::build_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            &format!("cannot read video {id}: {error}"),
        ),
        Err(error) => chat::build_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            &format!("cannot read video {id}: {error}"),
        ),
    }
}

/// Answers DELETE /v1/videos/{id}: cancels if active and deletes job and MP4.
async fn delete_video(State(shared): App, Path(id): Path<String>) -> Response {
    match shared.videos.delete(&id) {
        Ok(false) => {
            return chat::build_error_response(
                StatusCode::NOT_FOUND,
                "invalid_request_error",
                &format!("no video {id:?}"),
            );
        }
        Err(error) => {
            return chat::build_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                &format!("cannot delete video {id}: {error}"),
            );
        }
        Ok(true) => {}
    }
    build_json_response(
        json!({
            "id": id,
            "object": "video.deleted",
            "deleted": true,
        })
        .to_string(),
    )
}

/// Finds the served audio transcription model named `name` and returns its
/// index, or an HTTP status and message.
fn resolve_audio_model(shared: &Shared, name: Option<&str>) -> Result<usize, (StatusCode, String)> {
    let index = find_model_index_by_name(shared, name, transcribes_audio)
        .map_err(|message| (StatusCode::NOT_FOUND, message))?;
    let model = &shared.models[index];
    if !matches!(model.format, Format::NemotronTranscribe { .. }) {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("{} does not transcribe audio", model.id),
        ));
    }
    Ok(index)
}

/// Answers POST /v1/audio/transcriptions.
async fn answer_audio_transcriptions(
    State(shared): App,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    answer_audio(
        shared,
        peer,
        headers,
        body,
        audio::AudioEndpoint::Transcriptions,
    )
    .await
}

/// Answers POST /v1/audio/translations.
async fn answer_audio_translations(
    State(shared): App,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    answer_audio(
        shared,
        peer,
        headers,
        body,
        audio::AudioEndpoint::Translations,
    )
    .await
}

/// Answers an OpenAI Audio API request (transcription or English translation):
/// parses the multipart/form-data upload, resolves the audio model, tokenizes
/// the prompt, submits the job to the worker, and returns JSON, plain text,
/// verbose JSON or server-sent events.
async fn answer_audio(
    shared: Arc<Shared>,
    peer: SocketAddr,
    headers: HeaderMap,
    body: Body,
    endpoint: audio::AudioEndpoint,
) -> Response {
    let peer = peer.ip().to_string();
    let audio_limits = http::Limits {
        max_body_bytes: audio::MAX_AUDIO_BODY_BYTES,
        ..shared.limits
    };
    let body = match http::read_body(body, audio_limits).await {
        Ok(body) => body,
        Err(error) => return refuse_request(&peer, error),
    };
    let arrival = shared.arrivals.fetch_add(1, Ordering::Relaxed) + 1;
    engine::log(&format!(
        "http {arrival}: arrived from {peer}, {} body bytes",
        body.len()
    ));
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(String::from);
    let from = peer.clone();
    let handlers = shared.clone();
    let queued = tokio::task::spawn_blocking(move || {
        let parsed = audio::parse_audio_request(endpoint, content_type.as_deref(), &body)?;
        let index = match resolve_audio_model(&handlers, parsed.model.as_deref()) {
            Ok(index) => index,
            Err((status, message)) => {
                return Err(chat::Error { status, message });
            }
        };
        let audio_bytes = parsed.file.len();
        let filename = parsed.filename.as_deref().unwrap_or("audio").to_string();
        let streamed = parsed.stream;
        let can_align_audio = matches!(
            handlers.models[index].format,
            Format::NemotronTranscribe {
                can_align_audio: true
            }
        );
        let mut prepared = audio::prepare_request(
            parsed,
            index,
            can_align_audio,
            handlers.models[index].tokenizer,
        )?;
        let note = format!(
            "http {arrival} from {from}: audio {} ({filename}, {audio_bytes} bytes), {}",
            endpoint.task_name(),
            if streamed { "streamed" } else { "one response" }
        );
        let (cancel, events) = submit_request(prepared.build_worker_request(index, note))?;
        Ok::<_, chat::Error>((prepared, cancel, events))
    })
    .await;
    match queued {
        Ok(Ok((prepared, cancel, events))) => {
            if prepared.stream {
                audio::stream_response(prepared, cancel, events, shared.keepalive).await
            } else {
                audio::collect_response(prepared, cancel, events).await
            }
        }
        Ok(Err(error)) if error.status == StatusCode::NOT_FOUND => {
            chat::build_error_response(error.status, "invalid_request_error", &error.message)
        }
        Ok(Err(error)) => refuse_request(&peer, error),
        Err(error) => chat::build_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            &error.to_string(),
        ),
    }
}

/// Answers a request for an unknown path with 404.
async fn refuse_unknown_endpoint() -> Response {
    chat::build_error_response(
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        "no such endpoint",
    )
}

/// Answers a request with a method other than GET with 405.
async fn refuse_other_than_get() -> Response {
    chat::build_error_response(
        StatusCode::METHOD_NOT_ALLOWED,
        "invalid_request_error",
        "use GET",
    )
}

/// Answers a request with a method other than POST with 405.
async fn refuse_other_than_post() -> Response {
    chat::build_error_response(
        StatusCode::METHOD_NOT_ALLOWED,
        "invalid_request_error",
        "use POST",
    )
}

/// Answers a request with a method other than GET or POST with 405.
async fn refuse_other_than_get_or_post() -> Response {
    chat::build_error_response(
        StatusCode::METHOD_NOT_ALLOWED,
        "invalid_request_error",
        "use GET or POST",
    )
}

/// Answers a request with a method other than GET or DELETE with 405.
async fn refuse_other_than_get_or_delete() -> Response {
    chat::build_error_response(
        StatusCode::METHOD_NOT_ALLOWED,
        "invalid_request_error",
        "use GET or DELETE",
    )
}

/// Starts the server: it reads the settings, listens, starts the worker with
/// the models, and serves the routes until the stop.
fn main() {
    let started = Instant::now();
    let path = Arguments::parse()
        .config
        .unwrap_or_else(|| config::default_path().unwrap_or_else(|error| die(&error)));
    let configuration = config::read(&path).unwrap_or_else(|error| die(&error));
    let Some(port) = configuration.server.port else {
        die(&format!(
            "{}: no port; port sets the port to serve on",
            path.display()
        ))
    };
    let key = match &configuration.server.api_key_file {
        Some(file) => {
            std::fs::read_to_string(file).unwrap_or_else(|_| die(&format!("cannot open {file}")))
        }
        None => std::env::var("EREMITE_API_KEY").unwrap_or_default(),
    };
    let key = key.trim_end_matches(['\n', '\r', ' ']);
    if !(MIN_KEY_CHARS..=MAX_KEY_CHARS).contains(&key.len()) {
        die(&format!(
            "the API key (EREMITE_API_KEY or api_key_file) must have {MIN_KEY_CHARS} to {MAX_KEY_CHARS} characters"
        ));
    }
    let host: Ipv4Addr = if configuration.server.host == "localhost" {
        Ipv4Addr::LOCALHOST
    } else {
        configuration.server.host.parse().unwrap_or_else(|_| {
            die(&format!(
                "host takes an IPv4 address: {}",
                configuration.server.host
            ))
        })
    };
    // The port is taken before the models load, so that a busy port fails at
    // once.
    let listener = std::net::TcpListener::bind((host, port))
        .unwrap_or_else(|error| die(&format!("cannot listen on {host}:{port}: {error}")));
    listener
        .set_nonblocking(true)
        .unwrap_or_else(|error| die(&format!("cannot configure the listening socket: {error}")));

    // Each model's family, name and context.
    let mut served = Vec::new();
    let mut families = Vec::new();
    for model in &configuration.models {
        let family = Family::of(&model.engine.model).unwrap_or_else(|error| die(&error));
        let mut model = model.clone();
        let folder = model.engine.model.clone();
        model
            .fit_family(family, || d1::read_context(&folder))
            .unwrap_or_else(|error| die(&error));
        let mut options = model.engine.clone();
        options
            .configure(family)
            .unwrap_or_else(|error| die(&error));
        let id = model.id.clone().unwrap_or_else(|| match family {
            Family::DeepSeek => deepseek::DEFAULT_MODEL_ID.into(),
            Family::Inkling2 => inkling2::DEFAULT_MODEL_ID.into(),
            Family::Qwen4 => qwen4::DEFAULT_MODEL_ID.into(),
            Family::D1 => d1::derive_model_names(&model.engine.model).0,
            Family::MinimaxH3Image => image::DEFAULT_MODEL_ID.into(),
            Family::MinimaxH3Video => video::DEFAULT_MODEL_ID.into(),
            Family::NemotronTranscribe => audio::DEFAULT_MODEL_ID.into(),
        });
        if served
            .iter()
            .any(|settings: &worker::ModelSettings| settings.id.eq_ignore_ascii_case(&id))
        {
            die(&format!("two models named {id}: give one an id"));
        }
        served.push(worker::ModelSettings {
            id,
            options,
            idle_unload: model
                .idle_unload
                .unwrap_or(configuration.budgets.idle_unload_s),
            max_cached_states: model.max_cached_states,
            snapshot_prefill: model
                .snapshot_prefill
                .unwrap_or(configuration.budgets.snapshot_prefill),
            snapshot_interval: model
                .snapshot_interval
                .unwrap_or(configuration.budgets.snapshot_interval),
            default_size: model.default_size,
        });
        families.push(family);
    }
    // The model that ranks the web tool's search results, if one is set: a
    // served decision model.
    let ranking_model = configuration
        .server
        .search_ranking_model
        .as_ref()
        .map(|id| {
            let index = served
                .iter()
                .position(|settings| settings.id.eq_ignore_ascii_case(id))
                .unwrap_or_else(|| die(&format!("search_ranking_model: no model is named {id}")));
            match families[index] {
                Family::D1 => index,
                Family::DeepSeek | Family::Inkling2 | Family::Qwen4 => die(&format!(
                    "search_ranking_model: {id} generates text: it makes no decisions"
                )),
                Family::MinimaxH3Image => die(&format!(
                    "search_ranking_model: {id} is an image model: it makes no decisions"
                )),
                Family::MinimaxH3Video => die(&format!(
                    "search_ranking_model: {id} is a video model: it makes no decisions"
                )),
                Family::NemotronTranscribe => die(&format!(
                    "search_ranking_model: {id} is an audio transcription model: it makes no decisions"
                )),
            }
        });
    // The folder of the saved states. There is none without a folder, or with
    // state_disk 0.
    let state_dir = (configuration.budgets.state_disk_gb > 0.0)
        .then(|| {
            configuration
                .server
                .state_dir
                .as_ref()
                .map(PathBuf::from)
                .or_else(config::default_state_dir)
        })
        .flatten();
    // The terminal UI takes the terminal before the engine starts to log.
    let settings = &configuration.server;
    let opened = if settings.tui {
        let wait = Duration::from_secs_f64(settings.tui_background_answer_wait_s);
        let opened = ui::terminal::enter(settings.tui_theme, wait);
        if opened.is_none() {
            engine::log("tui: stderr is not a terminal that can show the terminal UI");
        }
        opened
    } else {
        None
    };
    /// Stops any active SearXNG child and restores the terminal before a fatal exit.
    extern "C" fn cleanup_with_terminal_on_die() {
        codex::search::stop_searxng_on_die();
        ui::terminal::leave_before_fatal_error();
    }

    // The log keeps its lines, each with its model, for GET /v1/log with the
    // terminal UI or without it; without it, each line also goes to stderr.
    let on_die: Option<extern "C" fn()> = Some(if opened.is_some() {
        cleanup_with_terminal_on_die
    } else {
        codex::search::stop_searxng_on_die
    });
    let on_log = Some(ui::log::ENGINE_LOG_HOOK);
    let view_options = make_view_options(settings);
    if !worker::start(
        served.clone(),
        configuration.budgets.clone(),
        state_dir,
        on_log,
        on_die,
        view_options,
    ) {
        // The exit gives the terminal back first, as enter() arranged.
        exit(2);
    }
    let loaded = worker::list_models();
    let mut served_models = Vec::new();
    for (index, ((_, tokenizer, settings), family)) in loaded.iter().zip(&families).enumerate() {
        let (ctx, id) = (settings.options.ctx as usize, settings.id.clone());
        let tokenizer = *tokenizer;
        let format = match family {
            Family::DeepSeek => Format::DeepSeek(deepseek::Defaults::new(id.clone())),
            Family::Inkling2 => Format::Inkling2(inkling2::Defaults::new(id.clone())),
            Family::Qwen4 => Format::Qwen4(qwen4::Defaults::new(id.clone())),
            Family::D1 => Format::D1(
                d1::Checkpoint::read(&settings.options.model, tokenizer)
                    .unwrap_or_else(|error| die(&error)),
            ),
            Family::MinimaxH3Image => Format::MinimaxH3Image(
                worker::image_limits(index)
                    .unwrap_or_else(|| die(&format!("{id}: image model reported no limits"))),
            ),
            Family::MinimaxH3Video => Format::MinimaxH3Video(
                worker::video_limits(index)
                    .unwrap_or_else(|| die(&format!("{id}: video model reported no limits"))),
            ),
            Family::NemotronTranscribe => Format::NemotronTranscribe {
                can_align_audio: worker::can_align_audio(index),
            },
        };
        let name = match family {
            Family::DeepSeek => "DeepSeek V4.1 Flash (eremite)".to_string(),
            Family::Inkling2 => inkling2::DISPLAY_NAME.to_string(),
            Family::Qwen4 => qwen4::DISPLAY_NAME.to_string(),
            Family::D1 => d1::derive_model_names(&settings.options.model).1,
            Family::MinimaxH3Image => image::DISPLAY_NAME.to_string(),
            Family::MinimaxH3Video => video::DISPLAY_NAME.to_string(),
            Family::NemotronTranscribe => audio::DISPLAY_NAME.to_string(),
        };
        let extra = match &format {
            Format::MinimaxH3Video(limits) => format!(
                ", {}, {} steps",
                engine::VideoVariant::from_raw(limits.variant).name(),
                limits.default_steps
            ),
            _ => String::new(),
        };
        worker::log_model_line(
            served_models.len(),
            &format!(
                "serving {id} at http://{host}:{port}/v1 (context {ctx} tokens{}{}{extra})",
                if settings
                    .options
                    .deepseek()
                    .is_some_and(|deepseek| deepseek.experts.is_some())
                {
                    ", GGUF experts"
                } else {
                    ""
                },
                if settings.options.draft > 0 {
                    ", drafts"
                } else {
                    ""
                }
            ),
        );
        served_models.push(Served {
            id,
            name,
            ctx,
            tokenizer,
            format,
            folder: settings.options.model.clone(),
            setting_keys: config::list_model_keys(*family),
            max_drafts: config::max_drafts_for_family(*family),
        });
    }
    // The ranking model's prompts take its checkpoint and its tokenizer.
    let ranker = ranking_model.and_then(|index| match &served_models[index] {
        Served {
            id,
            tokenizer,
            format: Format::D1(checkpoint),
            ..
        } => Some(codex::search::Ranker {
            id: id.clone(),
            model_index: index,
            checkpoint: checkpoint.clone(),
            tokenizer: *tokenizer,
        }),
        _ => None,
    });
    let view = opened.map(|opened| {
        let models = served_models
            .iter()
            .zip(&families)
            .map(|(model, family)| ui::view::ViewModel {
                info: ui::frame::ModelInfo {
                    name: model.id.clone(),
                    kind: match family {
                        Family::DeepSeek
                        | Family::Inkling2
                        | Family::Qwen4
                        | Family::NemotronTranscribe => ui::frame::Kind::Llm,
                        Family::D1 => ui::frame::Kind::Decision,
                        Family::MinimaxH3Image => ui::frame::Kind::Image,
                        Family::MinimaxH3Video => ui::frame::Kind::Video,
                    },
                },
                tokenizer: model.tokenizer,
                find_role: match family {
                    Family::DeepSeek => deepseek::find_role_of_token,
                    Family::Inkling2 => inkling2::find_role_of_token,
                    Family::Qwen4 => qwen4::find_role_of_token,
                    // Decision, image, video and audio models keep no
                    // role-delimited chat transcripts for the view.
                    Family::D1
                    | Family::MinimaxH3Image
                    | Family::MinimaxH3Video
                    | Family::NemotronTranscribe => |_| None,
                },
            })
            .collect();
        let windows = ui::samples::Windows {
            now: settings.tui_now_window_s,
            recent: settings.tui_recent_window_s,
            history: settings.tui_history_window_s,
        };
        ui::view::start_view(opened, models, format!("{host}:{port}"), started, windows)
    });
    if !host.is_loopback() {
        engine::log(&format!(
            "warning: plain HTTP on {host}: keys and conversations cross the network unencrypted"
        ));
    }
    let shared = Arc::new(Shared {
        key: Sha256::digest(key.as_bytes()).into(),
        started: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_secs()),
        arrivals: AtomicU64::new(0),
        models: served_models,
        search: {
            let dir = configuration
                .server
                .searxng_dir
                .as_deref()
                .map(PathBuf::from)
                .or_else(config::default_searxng_dir);
            // Without HOME, the folder is relative to the current one.
            let dir = dir.unwrap_or_else(|| PathBuf::from(".eremite/searxng"));
            let socket = configuration
                .server
                .searxng_socket
                .as_deref()
                .map_or_else(|| dir.join("eremite.sock"), PathBuf::from);
            let mut service = codex::search::Service::new(
                dir,
                socket,
                codex::search::AddressPolicy::Public,
                codex::search::Times {
                    timeout: Duration::from_secs_f64(configuration.server.search_timeout_s),
                    searxng_idle: Duration::from_secs_f64(configuration.server.searxng_idle_s),
                    session_idle: Duration::from_secs_f64(
                        configuration.server.search_session_idle_s,
                    ),
                },
            );
            if let Some(folder) = settings.search_folder(std::env::var_os("HOME")) {
                service = service.with_search_dir(folder);
            }
            match ranker {
                Some(ranker) => service.with_ranker(ranker),
                None => service,
            }
        },
        videos: {
            let dir = settings
                .video_folder(std::env::var_os("HOME"))
                .unwrap_or_else(|| PathBuf::from(".eremite/videos"));
            video::VideoStore::new(dir)
        },
        limits: http::Limits {
            timeout: Duration::from_secs_f64(configuration.server.http_timeout_s),
            ..http::DEFAULT_LIMITS
        },
        keepalive: Duration::from_secs_f64(configuration.server.keepalive_s),
        windows: ui::samples::Windows {
            now: settings.tui_now_window_s,
            recent: settings.tui_recent_window_s,
            history: settings.tui_history_window_s,
        },
    });
    let (stopper, limits) = (shared.clone(), shared.limits);
    let app = Router::new()
        .route("/health", get(report_health))
        .route("/v1/health", get(report_health))
        .route(
            "/v1/status",
            get(report_server_status).fallback(refuse_other_than_get),
        )
        .route("/v1/log", get(report_log).fallback(refuse_other_than_get))
        .route(
            "/status",
            get(report_server_status).fallback(refuse_other_than_get),
        )
        .route(
            "/v1/control",
            get(report_control_status).fallback(refuse_other_than_get),
        )
        .route(
            "/v1/control/yield",
            post(request_yield).fallback(refuse_other_than_post),
        )
        .route(
            "/v1/control/resume",
            post(request_resume).fallback(refuse_other_than_post),
        )
        .route(
            "/v1/control/stop",
            post(request_server_stop).fallback(refuse_other_than_post),
        )
        .route(
            "/v1/models",
            get(list_served_models).fallback(refuse_other_than_get),
        )
        .route(
            "/v1/codex/models",
            get(list_codex_models).fallback(refuse_other_than_get),
        )
        .route(
            "/v1/alpha/search",
            post(answer_search).fallback(refuse_other_than_post),
        )
        .route(
            "/alpha/search",
            post(answer_search).fallback(refuse_other_than_post),
        )
        .route(
            "/codex/models",
            get(list_codex_models).fallback(refuse_other_than_get),
        )
        .route(
            "/models",
            get(list_served_models).fallback(refuse_other_than_get),
        )
        .route(
            "/v1/models/{id}",
            get(report_model_status).fallback(refuse_other_than_get),
        )
        .route(
            "/models/{id}",
            get(report_model_status).fallback(refuse_other_than_get),
        )
        .route(
            "/v1/models/{id}/sessions/{session}",
            get(report_session_text)
                .merge(delete(delete_session_state))
                .fallback(refuse_other_than_get_or_delete),
        )
        .route(
            "/v1/models/{id}/sessions/{session}/unload",
            post(unload_session_state).fallback(refuse_other_than_post),
        )
        .route(
            "/v1/chat/completions",
            post(answer_chat_completions).fallback(refuse_other_than_post),
        )
        .route(
            "/chat/completions",
            post(answer_chat_completions).fallback(refuse_other_than_post),
        )
        .route(
            "/v1/responses",
            post(answer_responses).fallback(refuse_other_than_post),
        )
        .route(
            "/responses",
            post(answer_responses).fallback(refuse_other_than_post),
        )
        .route(
            "/v1/decisions",
            post(answer_decisions).fallback(refuse_other_than_post),
        )
        .route(
            "/decisions",
            post(answer_decisions).fallback(refuse_other_than_post),
        )
        .route(
            "/v1/images/generations",
            post(answer_image_generations).fallback(refuse_other_than_post),
        )
        .route(
            "/images/generations",
            post(answer_image_generations).fallback(refuse_other_than_post),
        )
        .route(
            "/v1/images/edits",
            post(answer_image_edits).fallback(refuse_other_than_post),
        )
        .route(
            "/images/edits",
            post(answer_image_edits).fallback(refuse_other_than_post),
        )
        .route(
            "/v1/videos",
            get(list_videos)
                .post(answer_video_create)
                .fallback(refuse_other_than_get_or_post),
        )
        .route(
            "/videos",
            get(list_videos)
                .post(answer_video_create)
                .fallback(refuse_other_than_get_or_post),
        )
        .route(
            "/v1/videos/{id}",
            get(get_video)
                .delete(delete_video)
                .fallback(refuse_other_than_get_or_delete),
        )
        .route(
            "/videos/{id}",
            get(get_video)
                .delete(delete_video)
                .fallback(refuse_other_than_get_or_delete),
        )
        .route(
            "/v1/videos/{id}/content",
            get(get_video_content).fallback(refuse_other_than_get),
        )
        .route(
            "/videos/{id}/content",
            get(get_video_content).fallback(refuse_other_than_get),
        )
        .route(
            "/v1/audio/transcriptions",
            post(answer_audio_transcriptions).fallback(refuse_other_than_post),
        )
        .route(
            "/audio/transcriptions",
            post(answer_audio_transcriptions).fallback(refuse_other_than_post),
        )
        .route(
            "/v1/audio/translations",
            post(answer_audio_translations).fallback(refuse_other_than_post),
        )
        .route(
            "/audio/translations",
            post(answer_audio_translations).fallback(refuse_other_than_post),
        )
        .fallback(refuse_unknown_endpoint)
        .layer(middleware::from_fn_with_state(shared.clone(), authorize))
        .with_state(shared);

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap_or_else(|error| die(&format!("cannot start the runtime: {error}")));
    let idle = stopper.clone();
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::from_std(listener)
            .unwrap_or_else(|error| die(&error.to_string()));
        // The engine owns the stop on SIGINT or SIGTERM. The engine then ends
        // every open response, and the worker saves the states. The server
        // stops accepting only once the worker has ended: while the states
        // are saved, with their folder locked, the address still answers, so
        // a new server started once nothing answers finds the folder free.
        let ended = worker::wait_for_end();
        // SearXNG, if the web tool started it, stops when idle.
        tokio::spawn(async move { idle.search.stop_searxng_when_idle().await });
        http::serve(listener, app, ended, limits).await;
    });
    stopper.search.stop_searxng();
    worker::stop();
    if let Some(view) = view {
        view.finish();
    }
}

/// Returns what the views of the server's status ask of the worker, with the
/// server's `settings`: the experts of each decoding request's latest tokens,
/// for the expert maps, and the lines of the log about each model.
fn make_view_options(settings: &config::Server) -> worker::ViewOptions {
    worker::ViewOptions {
        kept_route_tokens: settings.tui_expert_map_tokens,
        on_model_log: Some(ui::log::keep_model_line),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The status keeps the experts of each decoding request's latest tokens
    /// without the terminal UI too, for the desktop app's Experts view.
    #[test]
    fn the_status_keeps_experts_without_the_terminal_ui() {
        let settings = config::Server::default();
        assert!(!settings.tui);
        let options = make_view_options(&settings);
        assert_eq!(options.kept_route_tokens, settings.tui_expert_map_tokens);
    }

    /// A session transcript lookup blocked by a long worker operation answers
    /// HTTP 503 instead of HTTP 404.
    #[test]
    fn session_lookup_unavailable_maps_to_503_and_missing_to_404() {
        let missing = build_session_lookup_error("model-a", 7, None);
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        let busy =
            build_session_lookup_error("model-a", 7, Some(worker::SessionTokensError::Unavailable));
        assert_eq!(busy.status(), StatusCode::SERVICE_UNAVAILABLE);
    }

    /// An explicit unknown model id is refused instead of silently routing to
    /// the sole served model.
    #[test]
    fn explicit_unknown_model_is_refused_without_silent_fallback() {
        let models = [("deepseek-v4.1-flash", true)];
        assert_eq!(
            select_model_index(&models, Some("deepseek-v4.1-flash"), false),
            Ok(0)
        );
        assert_eq!(
            select_model_index(&models, Some("DeepSeek-V4.1-Flash"), false),
            Ok(0)
        );
        let err = select_model_index(&models, Some("qwen4-35b-a3b"), false).unwrap_err();
        assert!(
            err.contains("qwen4-35b-a3b") && err.contains("deepseek-v4.1-flash"),
            "{err}"
        );
    }

    /// Omitted, null, and empty model fields are refused even when only one
    /// model answers the endpoint.
    #[test]
    fn omitted_null_and_empty_model_names_are_refused() {
        let models = [("deepseek-v4.1-flash", true)];
        let missing = select_model_index(&models, None, false).unwrap_err();
        assert!(
            missing.contains("names no model") && missing.contains("deepseek-v4.1-flash"),
            "{missing}"
        );
        let empty = select_model_index(&models, Some(""), false).unwrap_err();
        assert!(empty.contains("deepseek-v4.1-flash"), "{empty}");
        assert_eq!(extract_json_model_name(br#"{"messages":[]}"#), Ok(None));
        assert_eq!(
            extract_json_model_name(br#"{"model":null,"messages":[]}"#),
            Ok(None)
        );
    }

    /// Codex's `gpt-image-2` alias routes only on image endpoints with a single
    /// served image model and never falls back for other endpoints or names.
    #[test]
    fn codex_gpt_image_2_alias_routes_only_on_single_image_endpoint() {
        let single_image = [("deepseek-v4.1-flash", false), ("minimax-h3-image", true)];
        assert_eq!(
            select_model_index(&single_image, Some(CODEX_IMAGE_MODEL_ALIAS), true),
            Ok(1)
        );
        assert_eq!(
            select_model_index(&single_image, Some("GPT-IMAGE-2"), true),
            Ok(1)
        );
        // Non-image endpoint must not apply the Codex image alias.
        assert!(select_model_index(&single_image, Some(CODEX_IMAGE_MODEL_ALIAS), false).is_err());
        // Other unknown names on the image endpoint are still refused.
        assert!(select_model_index(&single_image, Some("dall-e-3"), true).is_err());
        // Omitted model on the image endpoint is also refused.
        assert!(select_model_index(&single_image, None, true).is_err());
        // Two served image models make the alias ambiguous and refuse it.
        let two_images = [("image-a", true), ("image-b", true)];
        assert!(select_model_index(&two_images, Some(CODEX_IMAGE_MODEL_ALIAS), true).is_err());
        // Zero served image models refuse the alias instead of routing to chat.
        let no_image = [("deepseek-v4.1-flash", false)];
        assert!(select_model_index(&no_image, Some(CODEX_IMAGE_MODEL_ALIAS), true).is_err());
    }

    /// Invalid JSON bodies and non-string model fields return a bad-request
    /// error instead of looking like an omitted model.
    #[test]
    fn malformed_json_and_non_string_model_return_bad_request() {
        assert!(extract_json_model_name(b"{bad json").is_err());
        assert!(extract_json_model_name(b"[]").is_err());
        assert!(extract_json_model_name(br#"{"model":123}"#).is_err());
    }
}
