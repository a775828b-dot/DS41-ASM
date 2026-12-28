// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust AOT OpenAI-compatible HTTP/SSE server (`axum` + `TCP_NODELAY`).
//!
//! Features:
//! - Zero-copy raw-byte `blake3` prefix fast-path (`p50 <= 3.0 ms` on `1M + 256`)
//! - Multi-alias model routing (`DeepSeek-V4.1-Flash-1214`, `DeepSeek-V4.1-Flash`,
//!   `DeepSeek-V4.1-Flash-1017`, `auto`, plus `[1m]`/`[128k]` context-suffix stripping)
//! - Immediate zero-buffer `<｜DSML｜>` & `<think>` streaming SSE flush (`TCP_NODELAY`)
//! - `248-bit` (`0xFE`) image-hash wide sentinel + `RadixTreeCore` + resident `32L ViT`
//! - OpenAI `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/models`,
//!   `/tokenize`, `/v1/cache/reset`, `/health`, `/metrics`.

use crate::dsml_stream::{DsmlStreamFsm, StreamEvent};
use crate::ffi::{
    Ds41RtEvent, Ds41RtImageInput, Ds41RtRequest, RuntimeBackend, DS41_RT_EV_ERROR,
    DS41_RT_EV_FINISHED, DS41_RT_EV_FIRST_TOKEN, DS41_RT_EV_TOKEN, DS41_RT_FINISH_LENGTH,
    DS41_RT_FINISH_STOP,
};
use crate::inc_tokenizer::{CacheHitKind, IncrementalTokenizer, ThinkingMode};
use crate::metrics::GatewayMetrics;
use crate::radix_prefix::RadixTreeCore;
use crate::vision_sentinel::{ProcessedVisionImage, VisionSentinelCache};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode, Uri};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Map, Value};
use std::collections::HashSet;
use std::convert::Infallible;
use std::ffi::CString;
use std::net::SocketAddr;
use std::os::raw::{c_int, c_void};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

pub struct ServerState {
    pub primary_model: String,
    pub listed_models: Vec<String>,
    pub accepted_models: HashSet<String>,
    pub api_key: Option<String>,
    pub max_context_tokens: usize,
    pub vision_enabled: bool,
    pub tokenizer: Arc<IncrementalTokenizer>,
    pub vision_cache: Arc<VisionSentinelCache>,
    pub radix: Arc<RadixTreeCore>,
    pub metrics: Arc<GatewayMetrics>,
    pub backend: Option<Arc<RuntimeBackend>>,
    pub req_counter: AtomicU64,
}

impl ServerState {
    pub fn resolve_model_name(&self, requested: Option<&str>) -> Result<String, String> {
        let raw = requested.unwrap_or("").trim();
        if raw.is_empty() || raw.eq_ignore_ascii_case("auto") {
            return Ok(self.primary_model.clone());
        }
        // Strip trailing context-length suffix such as `[1m]` or `[128k]`
        let normalized = strip_ctx_suffix(raw);
        if self.accepted_models.contains(normalized) || self.accepted_models.contains(raw) {
            return Ok(normalized.to_string());
        }
        Err(format!(
            "model '{raw}' not found; available models: {}",
            self.listed_models.join(", ")
        ))
    }

    fn check_auth(&self, headers: &HeaderMap) -> Result<(), Response> {
        let Some(expected) = self.api_key.as_deref() else {
            return Ok(());
        };
        if expected.is_empty() {
            return Ok(());
        }
        let bearer = headers
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")));
        let xkey = headers.get("x-api-key").and_then(|v| v.to_str().ok());
        if bearer == Some(expected) || xkey == Some(expected) {
            Ok(())
        } else {
            Err(api_error(
                StatusCode::UNAUTHORIZED,
                "invalid API key",
                "invalid_api_key",
            ))
        }
    }
}

fn strip_ctx_suffix(name: &str) -> &str {
    if let Some(open) = name.rfind('[') {
        if name.ends_with(']') {
            let inner = &name[open + 1..name.len() - 1];
            if inner.len() >= 2
                && inner[..inner.len() - 1].bytes().all(|b| b.is_ascii_digit())
                && matches!(inner.as_bytes()[inner.len() - 1], b'k' | b'K' | b'm' | b'M')
            {
                return &name[..open];
            }
        }
    }
    name
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn api_error(status: StatusCode, msg: impl Into<String>, code: &str) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "message": msg.into(),
                "type": "invalid_request_error",
                "code": code
            }
        })),
    )
        .into_response()
}

/// Custom `TcpListener` enforcing `TCP_NODELAY = true` on every accepted HTTP socket
/// so `<｜DSML｜>` tool-parameter close SSE frames flush immediately (< 1.0 ms).
pub struct NoDelayListener {
    inner: TcpListener,
}

impl NoDelayListener {
    pub fn new(inner: TcpListener) -> Self {
        Self { inner }
    }
}

pub struct NoDelayStream(TcpStream);

impl AsyncRead for NoDelayStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_read(cx, buf)
    }
}

impl AsyncWrite for NoDelayStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.0).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(cx)
    }
}

impl axum::serve::Listener for NoDelayListener {
    type Io = NoDelayStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        loop {
            match self.inner.accept().await {
                Ok((stream, addr)) => {
                    let _ = stream.set_nodelay(true);
                    return (NoDelayStream(stream), addr);
                }
                Err(_) => tokio::time::sleep(Duration::from_millis(5)).await,
            }
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        self.inner.local_addr()
    }
}

pub fn build_router(state: Arc<ServerState>) -> Router {
    Router::new()
        .route("/health", get(handle_health))
        .route("/metrics", get(handle_metrics))
        .route("/v1/models", get(handle_list_models))
        .route("/v1/models/{*model}", get(handle_get_model))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/responses", post(handle_responses))
        .route("/v1/completions", post(handle_completions))
        .route("/tokenize", post(handle_tokenize))
        .route("/v1/cache/reset", post(handle_cache_reset))
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(state)
}

async fn handle_health(State(state): State<Arc<ServerState>>) -> impl IntoResponse {
    Json(json!({
        "status": "ok",
        "engine": "ds41-asm-server",
        "primary_model": state.primary_model,
        "models": state.listed_models,
        "vision_enabled": state.vision_enabled,
        "backend_ready": state.backend.is_some(),
        "max_context_tokens": state.max_context_tokens,
    }))
}

async fn handle_metrics(
    State(state): State<Arc<ServerState>>,
    uri: Uri,
) -> Response {
    let radix_stats = state.radix.stats();
    let wants_json = uri
        .query()
        .is_some_and(|q| q.split('&').any(|kv| kv.eq_ignore_ascii_case("format=json")));
    if wants_json {
        let backend_m = state.backend.as_ref().and_then(|b| b.metrics_json());
        Json(state.metrics.snapshot_json(radix_stats, backend_m)).into_response()
    } else {
        (
            [(
                header::CONTENT_TYPE,
                HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
            )],
            state.metrics.render_prometheus(radix_stats),
        )
            .into_response()
    }
}

fn model_card(id: &str, state: &ServerState, created: u64) -> Value {
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": "ds41-asm",
        "root": state.primary_model,
        "parent": null,
        "max_model_len": state.max_context_tokens,
        "capabilities": {
            "chat": true,
            "tools": true,
            "reasoning": true,
            "vision": state.vision_enabled,
            "incremental_tokenizer": "blake3_O_delta_N",
            "image_sentinel": "248bit_0xFE"
        }
    })
}

async fn handle_list_models(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = state.check_auth(&headers) {
        return resp;
    }
    let created = unix_secs();
    let cards: Vec<Value> = state
        .listed_models
        .iter()
        .map(|id| model_card(id, &state, created))
        .collect();
    Json(json!({ "object": "list", "data": cards })).into_response()
}

async fn handle_get_model(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    Path(model): Path<String>,
) -> Response {
    if let Err(resp) = state.check_auth(&headers) {
        return resp;
    }
    match state.resolve_model_name(Some(&model)) {
        Ok(resolved) => Json(model_card(&resolved, &state, unix_secs())).into_response(),
        Err(e) => api_error(StatusCode::NOT_FOUND, e, "model_not_found"),
    }
}

async fn handle_cache_reset(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
) -> Response {
    if let Err(resp) = state.check_auth(&headers) {
        return resp;
    }
    state.tokenizer.clear_cache();
    state.radix.clear();
    if let Some(b) = &state.backend {
        if let Err(e) = b.reset_cache() {
            return api_error(StatusCode::INTERNAL_SERVER_ERROR, e, "cache_reset_error");
        }
    }
    Json(json!({ "status": "ok", "cache_reset": true })).into_response()
}

async fn handle_tokenize(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = state.check_auth(&headers) {
        return resp;
    }
    let t0 = Instant::now();
    // Try incremental chat path if `"messages"` is present
    if let Ok((_top, enc)) = state.tokenizer.encode_chat_from_raw_json(&body) {
        let total_us = t0.elapsed().as_micros() as u64;
        return Json(json!({
            "count": enc.token_ids.len(),
            "max_model_len": state.max_context_tokens,
            "tokens": enc.token_ids.as_ref(),
            "reused_tokens": enc.reused_tokens,
            "hit_kind": format!("{:?}", enc.hit_kind),
            "frontend_us": total_us,
        }))
        .into_response();
    }
    let val: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}"), "bad_json"),
    };
    if let Some(prompt) = val.get("prompt").and_then(Value::as_str) {
        let add_sp = val
            .get("add_special_tokens")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        match state.tokenizer.encode_raw_text(prompt, add_sp) {
            Ok(tokens) => Json(json!({
                "count": tokens.len(),
                "max_model_len": state.max_context_tokens,
                "tokens": tokens,
            }))
            .into_response(),
            Err(e) => api_error(StatusCode::BAD_REQUEST, e, "tokenize_error"),
        }
    } else {
        api_error(
            StatusCode::BAD_REQUEST,
            "provide 'messages' or 'prompt'",
            "missing_input",
        )
    }
}

#[derive(Clone, Debug)]
enum EngineStreamMsg {
    FirstToken {
        reused_prompt_tokens: u64,
    },
    Token {
        token_id: u32,
        logprob: f32,
        #[allow(dead_code)]
        ts_ns: u64,
    },
    Finished {
        reused_prompt_tokens: u64,
        generated_tokens: u32,
        finish_reason: u32,
        expanded_prompt_tokens: usize,
    },
    Error(String),
}

struct StreamBridgeCtx {
    tx: mpsc::UnboundedSender<EngineStreamMsg>,
}

unsafe extern "C" fn engine_event_trampoline(
    user_ctx: *mut c_void,
    ev: *const Ds41RtEvent,
) -> c_int {
    if user_ctx.is_null() || ev.is_null() {
        return 1;
    }
    let ctx = unsafe { &*(user_ctx as *const StreamBridgeCtx) };
    let e = unsafe { &*ev };
    let msg = match e.kind {
        DS41_RT_EV_FIRST_TOKEN => EngineStreamMsg::FirstToken {
            reused_prompt_tokens: e.reused_prompt_tokens,
        },
        DS41_RT_EV_TOKEN => EngineStreamMsg::Token {
            token_id: e.token_id,
            logprob: e.logprob,
            ts_ns: e.ts_ns,
        },
        DS41_RT_EV_FINISHED => EngineStreamMsg::Finished {
            reused_prompt_tokens: e.reused_prompt_tokens,
            generated_tokens: e.generated_tokens,
            finish_reason: e.finish_reason,
            expanded_prompt_tokens: e.token_id as usize,
        },
        DS41_RT_EV_ERROR => {
            let err = if e.error_msg.is_null() {
                "backend generation error".to_string()
            } else {
                unsafe { std::ffi::CStr::from_ptr(e.error_msg) }
                    .to_string_lossy()
                    .into_owned()
            };
            EngineStreamMsg::Error(err)
        }
        _ => return 0,
    };
    if ctx.tx.send(msg).is_err() {
        1
    } else {
        0
    }
}

fn spawn_backend_generation(
    backend: Arc<RuntimeBackend>,
    prompt_tokens: Arc<Vec<u32>>,
    boundaries: Vec<u64>,
    processed_images: Vec<ProcessedVisionImage>,
    image_positions: Vec<usize>,
    max_new_tokens: u32,
    temperature: f32,
    top_p: f32,
    seed: u64,
    want_logprobs: bool,
    top_logprobs: i32,
    ignore_eos: bool,
    is_thinking: bool,
    cache_salt: Option<String>,
) -> mpsc::UnboundedReceiver<EngineStreamMsg> {
    let (tx, rx) = mpsc::unbounded_channel();
    tokio::task::spawn_blocking(move || {
        let c_mimes: Vec<CString> = processed_images
            .iter()
            .map(|im| CString::new(im.mime_type.as_str()).unwrap_or_default())
            .collect();
        let rt_images: Vec<Ds41RtImageInput> = processed_images
            .iter()
            .enumerate()
            .map(|(i, im)| Ds41RtImageInput {
                raw_bytes: im.raw_bytes.as_ptr(),
                raw_len: im.raw_bytes.len(),
                mime_type: c_mimes[i].as_ptr(),
                rgb_bytes: im.rgb_bytes.as_ptr(),
                width: im.width,
                height: im.height,
                sentinel_id: im.sentinel_id,
                placeholder_pos: image_positions.get(i).copied().unwrap_or(0) as u32,
            })
            .collect();
        let c_salt = cache_salt.and_then(|s| CString::new(s).ok());
        let req = Ds41RtRequest {
            prompt_tokens: prompt_tokens.as_ptr(),
            num_prompt_tokens: prompt_tokens.len(),
            message_boundaries: boundaries.as_ptr(),
            num_message_boundaries: boundaries.len(),
            images: if rt_images.is_empty() {
                std::ptr::null()
            } else {
                rt_images.as_ptr()
            },
            num_images: rt_images.len(),
            max_new_tokens,
            temperature,
            top_p,
            seed,
            top_logprobs,
            want_logprobs: u8::from(want_logprobs),
            ignore_eos: u8::from(ignore_eos),
            is_thinking: u8::from(is_thinking),
            reserved: 0,
            cache_salt: c_salt.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        };
        let ctx = Box::new(StreamBridgeCtx { tx: tx.clone() });
        let ctx_ptr = Box::into_raw(ctx) as *mut c_void;
        let res = backend.generate_stream(&req, engine_event_trampoline, ctx_ptr);
        let _ = unsafe { Box::from_raw(ctx_ptr as *mut StreamBridgeCtx) };
        if let Err(e) = res {
            let _ = tx.send(EngineStreamMsg::Error(e));
        }
    });
    rx
}

async fn handle_chat_completions(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = state.check_auth(&headers) {
        return resp;
    }
    let t_fe = Instant::now();
    state.metrics.total_requests.fetch_add(1, Ordering::Relaxed);
    state.metrics.chat_requests.fetch_add(1, Ordering::Relaxed);

    let (top, encoded) = match state.tokenizer.encode_chat_from_raw_json(&body) {
        Ok(pair) => pair,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, e, "invalid_chat_request"),
    };

    let model_name = match state.resolve_model_name(top.get("model").and_then(Value::as_str)) {
        Ok(m) => m,
        Err(e) => return api_error(StatusCode::NOT_FOUND, e, "model_not_found"),
    };

    // Decode & compute 248-bit (0xFE) image-hash wide sentinels in pure Rust
    let mut processed_images = Vec::with_capacity(encoded.image_sources.len());
    let mut sentinels_for_radix = Vec::with_capacity(encoded.image_sources.len());
    let mut image_cache_hits = 0usize;
    for (idx, src) in encoded.image_sources.iter().enumerate() {
        match state.vision_cache.decode_and_sentinel(src) {
            Ok((img, was_hit)) => {
                if was_hit {
                    image_cache_hits += 1;
                }
                let pos = encoded
                    .image_placeholder_positions
                    .get(idx)
                    .copied()
                    .unwrap_or(0);
                sentinels_for_radix.push((pos, img.sentinel_id, img.sentinel_words));
                processed_images.push(img);
            }
            Err(e) => return api_error(StatusCode::BAD_REQUEST, e, "invalid_image"),
        }
    }
    if !processed_images.is_empty() {
        state
            .metrics
            .total_vision_images
            .fetch_add(processed_images.len() as u64, Ordering::Relaxed);
        state
            .metrics
            .total_vision_sentinel_hits
            .fetch_add(image_cache_hits as u64, Ordering::Relaxed);
    }

    // Radix prefix match with AVX-512 block matching + 248-bit (0xFE) sentinel verification
    let radix_match = state.radix.match_and_insert_fast(
        &encoded.token_ids,
        &sentinels_for_radix,
        encoded.reused_tokens,
    );
    let frontend_us = t_fe.elapsed().as_micros() as u64;
    state.metrics.record_frontend_us(frontend_us);
    match encoded.hit_kind {
        CacheHitKind::RawBlake3FastPath => {
            state.metrics.inc_tok_raw_hits.fetch_add(1, Ordering::Relaxed);
        }
        CacheHitKind::MessageChainIncremental => {
            state.metrics.inc_tok_msg_hits.fetch_add(1, Ordering::Relaxed);
        }
        CacheHitKind::ColdMiss => {
            state.metrics.inc_tok_misses.fetch_add(1, Ordering::Relaxed);
        }
    }
    state
        .metrics
        .total_prompt_tokens
        .fetch_add(encoded.token_ids.len() as u64, Ordering::Relaxed);
    state
        .metrics
        .total_reused_prefix_tokens
        .fetch_add(radix_match.matched_tokens as u64, Ordering::Relaxed);

    let Some(backend) = state.backend.clone() else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "no GPU/CPU runtime backend attached; run with --core and --backend-lib",
            "backend_unavailable",
        );
    };

    let stream = top.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = top
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let max_new_tokens = top
        .get("max_completion_tokens")
        .or_else(|| top.get("max_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(32768)
        .clamp(1, 65536) as u32;
    let temperature = top
        .get("temperature")
        .and_then(Value::as_f64)
        .unwrap_or(1.0) as f32;
    let top_p = top.get("top_p").and_then(Value::as_f64).unwrap_or(0.95) as f32;
    let req_seq = state.req_counter.fetch_add(1, Ordering::Relaxed);
    let default_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42)
        ^ req_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let seed = top.get("seed").and_then(Value::as_u64).unwrap_or(default_seed);
    let want_logprobs = top.get("logprobs").and_then(Value::as_bool).unwrap_or(false);
    let top_logprobs = top
        .get("top_logprobs")
        .and_then(Value::as_i64)
        .unwrap_or(0) as i32;
    let ignore_eos = top
        .get("ignore_eos")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let cache_salt = top
        .get("cache_salt")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let opts = crate::inc_tokenizer::ChatEncodeOptions::from_request_obj(&top);
    let is_thinking = opts.thinking_mode == ThinkingMode::Thinking;

    let prompt_tokens_count = encoded.token_ids.len();
    let req_id = format!("chatcmpl-ds41-{req_seq}");
    let created = unix_secs();

    let mut rx = spawn_backend_generation(
        backend,
        Arc::clone(&encoded.token_ids),
        encoded.message_boundaries,
        processed_images,
        encoded.image_placeholder_positions,
        max_new_tokens,
        temperature,
        top_p,
        seed,
        want_logprobs,
        top_logprobs,
        ignore_eos,
        is_thinking,
        cache_salt,
    );

    let hit_hdr = format!("{:?}", encoded.hit_kind);
    let mut extra_headers = HeaderMap::new();
    let _ = extra_headers.insert(
        "x-ds41-frontend-us",
        HeaderValue::from_str(&frontend_us.to_string()).unwrap(),
    );
    let _ = extra_headers.insert(
        "x-ds41-inc-tok-hit",
        HeaderValue::from_str(&hit_hdr).unwrap(),
    );
    let _ = extra_headers.insert(
        "x-ds41-reused-tokens",
        HeaderValue::from_str(&radix_match.matched_tokens.to_string()).unwrap(),
    );
    let _ = extra_headers.insert(
        "x-ds41-sentinel-hits",
        HeaderValue::from_str(&radix_match.matched_images.to_string()).unwrap(),
    );

    if stream {
        let tokenizer = Arc::clone(&state.tokenizer);
        let metrics = Arc::clone(&state.metrics);
        let req_id_s = req_id.clone();
        let model_s = model_name.clone();

        let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<SseEvent, Infallible>>();
        tokio::spawn(async move {
            let mut fsm = DsmlStreamFsm::new(req_id_s.clone(), is_thinking);
            let mut decoded_ids: Vec<u32> = Vec::with_capacity(max_new_tokens.min(4096) as usize);
            let mut pending_tok_start = 0usize;
            let mut role_sent = false;
            let mut cached_tokens: u64 = 0;
            let mut expanded_prompt_toks: usize = 0;
            let mut gen_tokens: u32 = 0;
            let mut finish_str = "stop";

            let send_chunk = |delta: Value, fin: Option<&str>| {
                let chunk = json!({
                    "id": req_id_s,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_s,
                    "choices": [{
                        "index": 0,
                        "delta": delta,
                        "finish_reason": fin,
                    }]
                });
                let _ = sse_tx.send(Ok(SseEvent::default().data(chunk.to_string())));
            };

            loop {
                let msg = tokio::select! {
                    biased;
                    _ = sse_tx.closed() => break,
                    m = rx.recv() => match m {
                        Some(v) => v,
                        None => break,
                    },
                };
                match msg {
                    EngineStreamMsg::FirstToken {
                        reused_prompt_tokens,
                    } => {
                        cached_tokens = reused_prompt_tokens.max(cached_tokens);
                        if !role_sent {
                            send_chunk(json!({"role": "assistant", "content": ""}), None);
                            role_sent = true;
                        }
                    }
                    EngineStreamMsg::Token { token_id, .. } => {
                        if !role_sent {
                            send_chunk(json!({"role": "assistant", "content": ""}), None);
                            role_sent = true;
                        }
                        if token_id == tokenizer.eos_token_id {
                            continue;
                        }
                        gen_tokens += 1;
                        decoded_ids.push(token_id);
                        // O(1) incremental tail-window UTF-8 decoding (avoids O(N^2) re-decode on 64K streams)
                        let tail_piece =
                            tokenizer.decode_tokens(&decoded_ids[pending_tok_start..], false);
                        if !tail_piece.is_empty() && !tail_piece.ends_with('\u{FFFD}') {
                            pending_tok_start = decoded_ids.len();
                            for ev in fsm.push_text(&tail_piece) {
                                emit_stream_event(ev, &send_chunk, &metrics);
                            }
                        }
                    }
                    EngineStreamMsg::Finished {
                        reused_prompt_tokens,
                        generated_tokens,
                        finish_reason,
                        expanded_prompt_tokens,
                    } => {
                        cached_tokens = reused_prompt_tokens.max(cached_tokens);
                        expanded_prompt_toks = expanded_prompt_toks.max(expanded_prompt_tokens);
                        if generated_tokens > gen_tokens {
                            gen_tokens = generated_tokens;
                        }
                        if pending_tok_start < decoded_ids.len() {
                            let tail_piece =
                                tokenizer.decode_tokens(&decoded_ids[pending_tok_start..], false);
                            pending_tok_start = decoded_ids.len();
                            if !tail_piece.is_empty() {
                                for ev in fsm.push_text(&tail_piece) {
                                    emit_stream_event(ev, &send_chunk, &metrics);
                                }
                            }
                        }
                        for ev in fsm.finish() {
                            emit_stream_event(ev, &send_chunk, &metrics);
                        }
                        finish_str = if fsm.has_tool_calls() {
                            "tool_calls"
                        } else if finish_reason == DS41_RT_FINISH_LENGTH {
                            "length"
                        } else {
                            "stop"
                        };
                        break;
                    }
                    EngineStreamMsg::Error(e) => {
                        let err_chunk = json!({"error": {"message": e, "type": "server_error"}});
                        let _ = sse_tx.send(Ok(SseEvent::default().data(err_chunk.to_string())));
                        let _ = sse_tx.send(Ok(SseEvent::default().data("[DONE]")));
                        return;
                    }
                }
            }
            metrics
                .total_generated_tokens
                .fetch_add(gen_tokens as u64, Ordering::Relaxed);
            send_chunk(json!({}), Some(finish_str));
            if include_usage {
                let eff_prompt_tokens = prompt_tokens_count
                    .max(expanded_prompt_toks)
                    .max(cached_tokens as usize);
                let cache_miss_tokens = (eff_prompt_tokens as u64).saturating_sub(cached_tokens);
                let usage_chunk = json!({
                    "id": req_id_s,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_s,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": eff_prompt_tokens,
                        "completion_tokens": gen_tokens,
                        "total_tokens": eff_prompt_tokens + gen_tokens as usize,
                        "prompt_cache_hit_tokens": cached_tokens,
                        "prompt_cache_miss_tokens": cache_miss_tokens,
                        "prompt_tokens_details": {
                            "cached_tokens": cached_tokens
                        }
                    }
                });
                let _ = sse_tx.send(Ok(SseEvent::default().data(usage_chunk.to_string())));
            }
            let _ = sse_tx.send(Ok(SseEvent::default().data("[DONE]")));
        });

        let stream_body = tokio_stream::wrappers::UnboundedReceiverStream::new(sse_rx);
        let mut resp = Sse::new(stream_body)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response();
        resp.headers_mut().extend(extra_headers);
        resp
    } else {
        // Non-streaming completion
        let mut fsm = DsmlStreamFsm::new(req_id.clone(), is_thinking);
        let mut decoded_ids: Vec<u32> = Vec::with_capacity(max_new_tokens.min(4096) as usize);
        let mut token_logprobs: Vec<Value> = Vec::new();
        let mut cached_tokens: u64 = 0;
        let mut expanded_prompt_toks: usize = 0;
        let mut gen_tokens: u32 = 0;
        let mut finish_reason = DS41_RT_FINISH_STOP;

        while let Some(msg) = rx.recv().await {
            match msg {
                EngineStreamMsg::FirstToken {
                    reused_prompt_tokens,
                } => {
                    cached_tokens = reused_prompt_tokens.max(cached_tokens);
                }
                EngineStreamMsg::Token {
                    token_id, logprob, ..
                } => {
                    if token_id == state.tokenizer.eos_token_id {
                        continue;
                    }
                    gen_tokens += 1;
                    decoded_ids.push(token_id);
                    if want_logprobs {
                        let tok_str = state.tokenizer.decode_single_token(token_id);
                        token_logprobs.push(json!({
                            "token": tok_str,
                            "token_id": token_id,
                            "logprob": logprob,
                        }));
                    }
                }
                EngineStreamMsg::Finished {
                    reused_prompt_tokens,
                    generated_tokens,
                    finish_reason: fr,
                    expanded_prompt_tokens,
                } => {
                    cached_tokens = reused_prompt_tokens.max(cached_tokens);
                    expanded_prompt_toks = expanded_prompt_toks.max(expanded_prompt_tokens);
                    if generated_tokens > gen_tokens {
                        gen_tokens = generated_tokens;
                    }
                    finish_reason = fr;
                    break;
                }
                EngineStreamMsg::Error(e) => {
                    return api_error(StatusCode::INTERNAL_SERVER_ERROR, e, "generation_error");
                }
            }
        }
        state
            .metrics
            .total_generated_tokens
            .fetch_add(gen_tokens as u64, Ordering::Relaxed);

        let full_text = state.tokenizer.decode_tokens(&decoded_ids, false);
        let mut events = fsm.push_text(&full_text);
        events.extend(fsm.finish());

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<(String, String, String)> = Vec::new();
        for ev in events {
            match ev {
                StreamEvent::Reasoning(r) => reasoning.push_str(&r),
                StreamEvent::Content(c) => content.push_str(&c),
                StreamEvent::ToolCallStart { index, id, name } => {
                    if index >= tool_calls.len() {
                        tool_calls.resize(index + 1, (String::new(), String::new(), String::new()));
                    }
                    tool_calls[index].0 = id;
                    tool_calls[index].1 = name;
                    state
                        .metrics
                        .dsml_tool_calls_emitted
                        .fetch_add(1, Ordering::Relaxed);
                }
                StreamEvent::ToolCallArguments {
                    index,
                    arguments_delta,
                    param_close_at,
                } => {
                    if let Some(t0) = param_close_at {
                        state
                            .metrics
                            .record_dsml_flush_us(t0.elapsed().as_micros() as u64);
                    }
                    if index < tool_calls.len() {
                        tool_calls[index].2.push_str(&arguments_delta);
                    }
                }
            }
        }

        let finish_str = if !tool_calls.is_empty() {
            "tool_calls"
        } else if finish_reason == DS41_RT_FINISH_LENGTH {
            "length"
        } else {
            "stop"
        };

        let mut msg_obj = Map::new();
        msg_obj.insert("role".to_string(), json!("assistant"));
        msg_obj.insert(
            "content".to_string(),
            if content.is_empty() && !tool_calls.is_empty() {
                Value::Null
            } else {
                json!(content)
            },
        );
        if !reasoning.is_empty() {
            msg_obj.insert("reasoning_content".to_string(), json!(reasoning));
        }
        if !tool_calls.is_empty() {
            let tcs: Vec<Value> = tool_calls
                .into_iter()
                .map(|(id, name, args)| {
                    json!({
                        "id": id,
                        "type": "function",
                        "function": { "name": name, "arguments": args }
                    })
                })
                .collect();
            msg_obj.insert("tool_calls".to_string(), Value::Array(tcs));
        }

        let mut choice_obj = json!({
            "index": 0,
            "message": Value::Object(msg_obj),
            "finish_reason": finish_str,
        });
        if want_logprobs {
            choice_obj["logprobs"] = json!({ "content": token_logprobs });
        }

        let eff_prompt_tokens = prompt_tokens_count
            .max(expanded_prompt_toks)
            .max(cached_tokens as usize);
        let cache_miss_tokens = (eff_prompt_tokens as u64).saturating_sub(cached_tokens);
        let body_json = json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [choice_obj],
            "usage": {
                "prompt_tokens": eff_prompt_tokens,
                "completion_tokens": gen_tokens,
                "total_tokens": eff_prompt_tokens + gen_tokens as usize,
                "prompt_cache_hit_tokens": cached_tokens,
                "prompt_cache_miss_tokens": cache_miss_tokens,
                "prompt_tokens_details": {
                    "cached_tokens": cached_tokens
                }
            },
            "ds41_telemetry": {
                "frontend_us": frontend_us,
                "inc_tok_hit": hit_hdr,
                "reused_prefix_tokens": radix_match.matched_tokens,
                "vision_sentinel_hits": radix_match.matched_images,
                "token_ids": decoded_ids,
            }
        });
        let mut resp = Json(body_json).into_response();
        resp.headers_mut().extend(extra_headers);
        resp
    }
}

fn emit_stream_event(
    ev: StreamEvent,
    send_chunk: &impl Fn(Value, Option<&str>),
    metrics: &GatewayMetrics,
) {
    match ev {
        StreamEvent::Reasoning(r) => {
            send_chunk(json!({"reasoning_content": r}), None);
        }
        StreamEvent::Content(c) => {
            send_chunk(json!({"content": c}), None);
        }
        StreamEvent::ToolCallStart { index, id, name } => {
            metrics
                .dsml_tool_calls_emitted
                .fetch_add(1, Ordering::Relaxed);
            send_chunk(
                json!({
                    "tool_calls": [{
                        "index": index,
                        "id": id,
                        "type": "function",
                        "function": { "name": name, "arguments": "" }
                    }]
                }),
                None,
            );
        }
        StreamEvent::ToolCallArguments {
            index,
            arguments_delta,
            param_close_at,
        } => {
            send_chunk(
                json!({
                    "tool_calls": [{
                        "index": index,
                        "function": { "arguments": arguments_delta }
                    }]
                }),
                None,
            );
            if let Some(t0) = param_close_at {
                metrics.record_dsml_flush_us(t0.elapsed().as_micros() as u64);
            }
        }
    }
}

/// OpenAI `/v1/responses` adapter translating `input` + `instructions` into Chat pipeline
/// and returning native OpenAI Responses API JSON / SSE events.
async fn handle_responses(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = state.check_auth(&headers) {
        return resp;
    }
    state.metrics.responses_requests.fetch_add(1, Ordering::Relaxed);
    let val: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}"), "bad_json"),
    };
    let Some(obj) = val.as_object() else {
        return api_error(StatusCode::BAD_REQUEST, "body must be JSON object", "bad_json");
    };
    let mut messages = Vec::new();
    if let Some(inst) = obj.get("instructions").and_then(Value::as_str) {
        messages.push(json!({"role": "system", "content": inst}));
    }
    match obj.get("input") {
        Some(Value::String(s)) => messages.push(json!({"role": "user", "content": s})),
        Some(Value::Array(arr)) => {
            for item in arr {
                if let Some(m) = item.as_object() {
                    if m.contains_key("role") {
                        messages.push(item.clone());
                    } else if let Some(t) = m.get("text").and_then(Value::as_str) {
                        messages.push(json!({"role": "user", "content": t}));
                    }
                }
            }
        }
        _ => return api_error(StatusCode::BAD_REQUEST, "missing 'input'", "missing_input"),
    }
    let want_stream = obj.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let mut chat_req = obj.clone();
    chat_req.remove("input");
    chat_req.remove("instructions");
    chat_req.insert("messages".to_string(), Value::Array(messages));
    chat_req.insert("stream".to_string(), Value::Bool(false));
    if let Some(mot) = obj.get("max_output_tokens") {
        chat_req.insert("max_tokens".to_string(), mot.clone());
    } else if !chat_req.contains_key("max_tokens") && !chat_req.contains_key("max_completion_tokens") {
        chat_req.insert("max_tokens".to_string(), json!(32768));
    }
    let chat_bytes = Bytes::from(serde_json::to_vec(&chat_req).unwrap_or_default());
    let chat_resp = handle_chat_completions(State(Arc::clone(&state)), headers, chat_bytes).await;
    if !chat_resp.status().is_success() {
        return chat_resp;
    }
    let resp_headers = chat_resp.headers().clone();
    let Ok(raw_body) = axum::body::to_bytes(chat_resp.into_body(), 64 * 1024 * 1024).await else {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "failed reading response body", "internal");
    };
    let Ok(chat_val) = serde_json::from_slice::<Value>(&raw_body) else {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "invalid backend response", "internal");
    };
    let resp_id = format!("resp_ds41_{}", state.req_counter.fetch_add(1, Ordering::Relaxed));
    let model = chat_val
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or(&state.primary_model)
        .to_string();
    let msg = &chat_val["choices"][0]["message"];
    let text = msg.get("content").and_then(Value::as_str).unwrap_or("").to_string();
    let reasoning = msg.get("reasoning_content").and_then(Value::as_str).unwrap_or("").to_string();
    let mut output_items: Vec<Value> = Vec::new();
    if !reasoning.is_empty() {
        output_items.push(json!({
            "type": "reasoning",
            "id": format!("rs_{resp_id}"),
            "summary": [{"type": "summary_text", "text": reasoning}]
        }));
    }
    if !text.is_empty() {
        output_items.push(json!({
            "type": "message",
            "id": format!("msg_{resp_id}"),
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}]
        }));
    }
    if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
        for tc in tcs {
            output_items.push(json!({
                "type": "function_call",
                "id": tc.get("id").cloned().unwrap_or(json!("call_0")),
                "call_id": tc.get("id").cloned().unwrap_or(json!("call_0")),
                "name": tc["function"]["name"],
                "arguments": tc["function"]["arguments"],
                "status": "completed"
            }));
        }
    }
    let prompt_t = chat_val["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    let comp_t = chat_val["usage"]["completion_tokens"].as_u64().unwrap_or(0);
    let cached_t = chat_val["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
    let resp_obj = json!({
        "id": resp_id,
        "object": "response",
        "created_at": unix_secs(),
        "status": "completed",
        "model": model,
        "output": output_items,
        "output_text": text,
        "usage": {
            "input_tokens": prompt_t,
            "output_tokens": comp_t,
            "total_tokens": prompt_t + comp_t,
            "prompt_cache_hit_tokens": cached_t,
            "prompt_cache_miss_tokens": prompt_t.saturating_sub(cached_t),
            "input_tokens_details": { "cached_tokens": cached_t }
        },
        "ds41_telemetry": chat_val.get("ds41_telemetry").cloned().unwrap_or(Value::Null),
    });

    if want_stream {
        let (tx, rx) = mpsc::unbounded_channel::<Result<SseEvent, Infallible>>();
        let _ = tx.send(Ok(SseEvent::default().event("response.created").data(
            json!({"type": "response.created", "response": {"id": resp_id, "status": "in_progress", "model": model}}).to_string()
        )));
        if !text.is_empty() {
            let _ = tx.send(Ok(SseEvent::default().event("response.output_text.delta").data(
                json!({"type": "response.output_text.delta", "delta": text}).to_string()
            )));
        }
        let _ = tx.send(Ok(SseEvent::default().event("response.completed").data(
            json!({"type": "response.completed", "response": resp_obj}).to_string()
        )));
        let _ = tx.send(Ok(SseEvent::default().data("[DONE]")));
        let stream_body = tokio_stream::wrappers::UnboundedReceiverStream::new(rx);
        let mut resp = Sse::new(stream_body).into_response();
        for k in ["x-ds41-frontend-us", "x-ds41-inc-tok-hit", "x-ds41-reused-tokens", "x-ds41-sentinel-hits"] {
            if let Some(v) = resp_headers.get(k) {
                resp.headers_mut().insert(k, v.clone());
            }
        }
        resp
    } else {
        let mut resp = Json(resp_obj).into_response();
        for k in ["x-ds41-frontend-us", "x-ds41-inc-tok-hit", "x-ds41-reused-tokens", "x-ds41-sentinel-hits"] {
            if let Some(v) = resp_headers.get(k) {
                resp.headers_mut().insert(k, v.clone());
            }
        }
        resp
    }
}

async fn handle_completions(
    State(state): State<Arc<ServerState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(resp) = state.check_auth(&headers) {
        return resp;
    }
    let val: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}"), "bad_json"),
    };
    let model_name = match state.resolve_model_name(val.get("model").and_then(Value::as_str)) {
        Ok(m) => m,
        Err(e) => return api_error(StatusCode::NOT_FOUND, e, "model_not_found"),
    };
    let prompt_str = val.get("prompt").and_then(Value::as_str).unwrap_or("");
    let tokens = match state.tokenizer.encode_raw_text(prompt_str, true) {
        Ok(t) => Arc::new(t),
        Err(e) => return api_error(StatusCode::BAD_REQUEST, e, "tokenize_error"),
    };
    let Some(backend) = state.backend.clone() else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "no GPU/CPU runtime backend attached",
            "backend_unavailable",
        );
    };
    let max_new_tokens = val
        .get("max_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(256)
        .clamp(1, 65536) as u32;
    let temperature = val
        .get("temperature")
        .and_then(Value::as_f64)
        .unwrap_or(1.0) as f32;
    let top_p = val.get("top_p").and_then(Value::as_f64).unwrap_or(0.95) as f32;
    let cmpl_seq = state.req_counter.fetch_add(1, Ordering::Relaxed);
    let default_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42)
        ^ cmpl_seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let seed = val.get("seed").and_then(Value::as_u64).unwrap_or(default_seed);
    let want_logprobs = val.get("logprobs").is_some_and(|v| !v.is_null());
    let ignore_eos = val
        .get("ignore_eos")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let prompt_len = tokens.len();
    let mut rx = spawn_backend_generation(
        backend,
        tokens,
        vec![prompt_len as u64],
        Vec::new(),
        Vec::new(),
        max_new_tokens,
        temperature,
        top_p,
        seed,
        want_logprobs,
        0,
        ignore_eos,
        false,
        None,
    );
    let mut out_ids = Vec::new();
    let mut out_lps = Vec::new();
    let mut cached = 0u64;
    while let Some(msg) = rx.recv().await {
        match msg {
            EngineStreamMsg::FirstToken {
                reused_prompt_tokens,
            } => cached = reused_prompt_tokens,
            EngineStreamMsg::Token {
                token_id, logprob, ..
            } => {
                if token_id == state.tokenizer.eos_token_id {
                    continue;
                }
                out_ids.push(token_id);
                out_lps.push(logprob);
            }
            EngineStreamMsg::Finished {
                reused_prompt_tokens,
                ..
            } => {
                cached = reused_prompt_tokens.max(cached);
                break;
            }
            EngineStreamMsg::Error(e) => {
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, e, "generation_error");
            }
        }
    }
    let text = state.tokenizer.decode_tokens(&out_ids, false);
    Json(json!({
        "id": format!("cmpl-ds41-{cmpl_seq}"),
        "object": "text_completion",
        "created": unix_secs(),
        "model": model_name,
        "choices": [{
            "index": 0,
            "text": text,
            "logprobs": if want_logprobs { json!({"token_logprobs": out_lps, "token_ids": out_ids}) } else { Value::Null },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": prompt_len,
            "completion_tokens": out_ids.len(),
            "total_tokens": prompt_len + out_ids.len(),
            "prompt_tokens_details": { "cached_tokens": cached }
        }
    }))
    .into_response()
}
