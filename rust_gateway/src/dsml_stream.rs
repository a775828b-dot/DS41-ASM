// SPDX-License-Identifier: Apache-2.0
//! Zero-buffer `<｜DSML｜>` & `<think>` streaming finite-state machine.
//!
//! Emits `delta.reasoning_content`, `delta.content`, and `delta.tool_calls` immediately
//! as tokens stream in. The moment a `<｜DSML｜ parameter ...>...</｜DSML｜ parameter>`
//! tag closes, the JSON argument delta is flushed straight to the `TCP_NODELAY` SSE
//! writer without waiting for `</｜DSML｜ invoke>` or `</｜DSML｜ calls>` (< 1.0 ms).

use std::time::Instant;

const DSML_MARKER: &str = "｜DSML｜";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

#[derive(Clone, Debug)]
pub enum StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArguments {
        index: usize,
        arguments_delta: String,
        /// Monotonic timestamp captured at the exact instant the DSML parameter tag closed.
        param_close_at: Option<Instant>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    Reasoning,
    Content,
    InCallsBlock,
    InInvokeHeader,
    InInvokeBody,
    InParamHeader,
    InParamValue {
        name: String,
        is_string: bool,
        value_buf: String,
    },
}

pub struct DsmlStreamFsm {
    req_id: String,
    state: State,
    pending: String,
    call_index: usize,
    in_call_open: bool,
    call_param_count: usize,
    total_tool_calls: usize,
}

impl DsmlStreamFsm {
    pub fn new(req_id: String, start_in_thinking: bool) -> Self {
        Self {
            req_id,
            state: if start_in_thinking {
                State::Reasoning
            } else {
                State::Content
            },
            pending: String::new(),
            call_index: 0,
            in_call_open: false,
            call_param_count: 0,
            total_tool_calls: 0,
        }
    }

    pub fn has_tool_calls(&self) -> bool {
        self.total_tool_calls > 0
    }

    /// Push newly decoded UTF-8 text from a single emitted token and return every
    /// immediately publishable stream event with zero extra buffering.
    pub fn push_text(&mut self, piece: &str) -> Vec<StreamEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        self.pending.push_str(piece);
        let mut events = Vec::new();
        self.drain(&mut events, false);
        events
    }

    /// Flush any trailing buffered bytes at EOS.
    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.drain(&mut events, true);
        if self.in_call_open {
            let closer = if self.call_param_count == 0 {
                "{}".to_string()
            } else {
                "}".to_string()
            };
            events.push(StreamEvent::ToolCallArguments {
                index: self.call_index,
                arguments_delta: closer,
                param_close_at: None,
            });
            self.in_call_open = false;
        }
        events
    }

    fn drain(&mut self, events: &mut Vec<StreamEvent>, eof: bool) {
        loop {
            match &mut self.state {
                State::Reasoning => {
                    if let Some(pos) = self.pending.find(THINK_CLOSE) {
                        if pos > 0 {
                            events.push(StreamEvent::Reasoning(self.pending[..pos].to_string()));
                        }
                        self.pending.drain(..pos + THINK_CLOSE.len());
                        self.state = State::Content;
                        continue;
                    }
                    // Also handle direct transition to DSML calls if model omitted </think>
                    if let Some(pos) = find_calls_open(&self.pending) {
                        if pos > 0 {
                            events.push(StreamEvent::Reasoning(self.pending[..pos].to_string()));
                        }
                        self.pending.drain(..pos);
                        self.state = State::Content;
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        partial_suffix_len(&self.pending, &[THINK_CLOSE, "<｜DSML｜"])
                    };
                    let emit_len = self.pending.len() - keep;
                    if emit_len > 0 {
                        events.push(StreamEvent::Reasoning(self.pending[..emit_len].to_string()));
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
                State::Content => {
                    // Strip stray leading <think> if model emitted it explicitly
                    if self.pending.starts_with(THINK_OPEN) {
                        self.pending.drain(..THINK_OPEN.len());
                        self.state = State::Reasoning;
                        continue;
                    }
                    if let Some((start, end)) = find_calls_open_span(&self.pending) {
                        if start > 0 {
                            let mut text = self.pending[..start].to_string();
                            // Trim DeepSeek's canonical "\n\n" separator before <｜DSML｜ calls>
                            if text.ends_with("\n\n") {
                                text.truncate(text.len() - 2);
                            }
                            if !text.is_empty() {
                                events.push(StreamEvent::Content(text));
                            }
                        }
                        self.pending.drain(..end);
                        self.state = State::InCallsBlock;
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        partial_suffix_len(
                            &self.pending,
                            &[
                                "\n\n<｜DSML｜ calls>",
                                "\n\n<｜DSML｜ tool_calls>",
                                "\n\n<｜DSML｜ function_calls>",
                                "\n\n<｜DSML｜tool_calls>",
                                "\n\n<｜DSML｜function_calls>",
                                "<｜DSML｜ calls>",
                                "<｜DSML｜ tool_calls>",
                                "<｜DSML｜ function_calls>",
                                "<｜DSML｜tool_calls>",
                                "<｜DSML｜function_calls>",
                                THINK_OPEN,
                            ],
                        )
                    };
                    let emit_len = self.pending.len() - keep;
                    if emit_len > 0 {
                        events.push(StreamEvent::Content(self.pending[..emit_len].to_string()));
                        self.pending.drain(..emit_len);
                    }
                    break;
                }
                State::InCallsBlock => {
                    let trimmed = self.pending.trim_start_matches(['\n', '\r', ' ', '\t']);
                    let trim_len = self.pending.len() - trimmed.len();
                    if trim_len > 0 {
                        self.pending.drain(..trim_len);
                    }
                    if let Some(end) = match_calls_close(&self.pending) {
                        self.pending.drain(..end);
                        self.state = State::Content;
                        continue;
                    }
                    if let Some(end) = match_invoke_open_prefix(&self.pending) {
                        self.pending.drain(..end);
                        self.state = State::InInvokeHeader;
                        continue;
                    }
                    if eof && !self.pending.is_empty() {
                        self.pending.clear();
                    }
                    break;
                }
                State::InInvokeHeader => {
                    if let Some(gt) = self.pending.find('>') {
                        let attrs = self.pending[..gt].to_string();
                        self.pending.drain(..gt + 1);
                        let name = extract_attr(&attrs, "name").unwrap_or_default();
                        let idx = self.total_tool_calls;
                        self.call_index = idx;
                        self.total_tool_calls += 1;
                        self.in_call_open = true;
                        self.call_param_count = 0;
                        let call_id = format!("call_{}_{}", self.req_id, idx);
                        events.push(StreamEvent::ToolCallStart {
                            index: idx,
                            id: call_id,
                            name,
                        });
                        self.state = State::InInvokeBody;
                        continue;
                    }
                    break;
                }
                State::InInvokeBody => {
                    let trimmed = self.pending.trim_start_matches(['\n', '\r', ' ', '\t']);
                    let trim_len = self.pending.len() - trimmed.len();
                    if trim_len > 0 {
                        self.pending.drain(..trim_len);
                    }
                    if let Some(end) = match_invoke_close(&self.pending) {
                        self.pending.drain(..end);
                        if self.in_call_open {
                            let closer = if self.call_param_count == 0 {
                                "{}".to_string()
                            } else {
                                "}".to_string()
                            };
                            events.push(StreamEvent::ToolCallArguments {
                                index: self.call_index,
                                arguments_delta: closer,
                                param_close_at: Some(Instant::now()),
                            });
                            self.in_call_open = false;
                        }
                        self.state = State::InCallsBlock;
                        continue;
                    }
                    if let Some(end) = match_param_open_prefix(&self.pending) {
                        self.pending.drain(..end);
                        self.state = State::InParamHeader;
                        continue;
                    }
                    break;
                }
                State::InParamHeader => {
                    if let Some(gt) = self.pending.find('>') {
                        let attrs = self.pending[..gt].to_string();
                        self.pending.drain(..gt + 1);
                        let name = extract_attr(&attrs, "name").unwrap_or_default();
                        let is_string = extract_attr(&attrs, "string")
                            .map(|v| v.eq_ignore_ascii_case("true"))
                            .unwrap_or(true);
                        self.state = State::InParamValue {
                            name,
                            is_string,
                            value_buf: String::new(),
                        };
                        continue;
                    }
                    break;
                }
                State::InParamValue {
                    name,
                    is_string,
                    value_buf,
                } => {
                    if let Some((start, end)) = find_param_close_span(&self.pending) {
                        value_buf.push_str(&self.pending[..start]);
                        self.pending.drain(..end);
                        let close_at = Instant::now();
                        let key_json =
                            serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_string());
                        let val_json = if *is_string {
                            serde_json::to_string(value_buf.as_str())
                                .unwrap_or_else(|_| "\"\"".to_string())
                        } else {
                            let trimmed = value_buf.trim();
                            // Validate JSON literal; fall back to JSON string if non-JSON
                            if serde_json::from_str::<serde_json::Value>(trimmed).is_ok() {
                                trimmed.to_string()
                            } else {
                                serde_json::to_string(value_buf.as_str())
                                    .unwrap_or_else(|_| "\"\"".to_string())
                            }
                        };
                        let prefix = if self.call_param_count == 0 { "{" } else { ", " };
                        self.call_param_count += 1;
                        let delta = format!("{prefix}{key_json}: {val_json}");
                        events.push(StreamEvent::ToolCallArguments {
                            index: self.call_index,
                            arguments_delta: delta,
                            param_close_at: Some(close_at),
                        });
                        self.state = State::InInvokeBody;
                        continue;
                    }
                    let keep = if eof {
                        0
                    } else {
                        partial_suffix_len(
                            &self.pending,
                            &["</｜DSML｜ parameter>", "</｜DSML｜parameter>"],
                        )
                    };
                    let take_len = self.pending.len() - keep;
                    if take_len > 0 {
                        value_buf.push_str(&self.pending[..take_len]);
                        self.pending.drain(..take_len);
                    }
                    break;
                }
            }
        }
    }
}

fn find_calls_open(s: &str) -> Option<usize> {
    find_calls_open_span(s).map(|(a, _)| a)
}

fn find_calls_open_span(s: &str) -> Option<(usize, usize)> {
    const TAGS: &[&str] = &[
        "<｜DSML｜ calls>",
        "<｜DSML｜ tool_calls>",
        "<｜DSML｜ function_calls>",
        "<｜DSML｜tool_calls>",
        "<｜DSML｜function_calls>",
    ];
    let mut best: Option<(usize, usize)> = None;
    for tag in TAGS {
        if let Some(pos) = s.find(tag) {
            let cand = (pos, pos + tag.len());
            if best.is_none_or(|b| cand.0 < b.0) {
                best = Some(cand);
            }
        }
    }
    best
}

fn match_calls_close(s: &str) -> Option<usize> {
    for tag in [
        "</｜DSML｜ calls>",
        "</｜DSML｜ tool_calls>",
        "</｜DSML｜ function_calls>",
        "</｜DSML｜tool_calls>",
        "</｜DSML｜function_calls>",
    ] {
        if s.starts_with(tag) {
            return Some(tag.len());
        }
    }
    None
}

fn match_invoke_open_prefix(s: &str) -> Option<usize> {
    for tag in ["<｜DSML｜ invoke", "<｜DSML｜invoke"] {
        if s.starts_with(tag) {
            return Some(tag.len());
        }
    }
    None
}

fn match_invoke_close(s: &str) -> Option<usize> {
    for tag in ["</｜DSML｜ invoke>", "</｜DSML｜invoke>"] {
        if s.starts_with(tag) {
            return Some(tag.len());
        }
    }
    None
}

fn match_param_open_prefix(s: &str) -> Option<usize> {
    for tag in ["<｜DSML｜ parameter", "<｜DSML｜parameter"] {
        if s.starts_with(tag) {
            return Some(tag.len());
        }
    }
    None
}

fn find_param_close_span(s: &str) -> Option<(usize, usize)> {
    const TAGS: &[&str] = &["</｜DSML｜ parameter>", "</｜DSML｜parameter>"];
    let mut best: Option<(usize, usize)> = None;
    for tag in TAGS {
        if let Some(pos) = s.find(tag) {
            let cand = (pos, pos + tag.len());
            if best.is_none_or(|b| cand.0 < b.0) {
                best = Some(cand);
            }
        }
    }
    best
}

fn extract_attr(attrs: &str, key: &str) -> Option<String> {
    let needle = format!("{key}=\"");
    let start = attrs.find(&needle)? + needle.len();
    let rest = &attrs[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

/// Returns the length of the longest suffix of `s` that is a proper prefix of any needle.
fn partial_suffix_len(s: &str, needles: &[&str]) -> usize {
    let sb = s.as_bytes();
    let mut max_keep = 0usize;
    for needle in needles {
        let nb = needle.as_bytes();
        let limit = sb.len().min(nb.len().saturating_sub(1));
        for k in (1..=limit).rev() {
            if k <= max_keep {
                break;
            }
            if sb[sb.len() - k..] == nb[..k] {
                max_keep = k;
                break;
            }
        }
    }
    // Ensure we never split a UTF-8 codepoint boundary
    while max_keep < sb.len() && !s.is_char_boundary(sb.len() - max_keep) {
        max_keep += 1;
    }
    let _ = DSML_MARKER;
    max_keep
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_dsml_v41_parameter_immediately_on_close() {
        let mut fsm = DsmlStreamFsm::new("test1".to_string(), true);
        let full = "step1</think>Running lookup\n\n<｜DSML｜ calls>\n\
            <｜DSML｜ invoke name=\"get_weather\">\n\
            <｜DSML｜ parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜ parameter>\n\
            <｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n\
            </｜DSML｜ invoke>\n</｜DSML｜ calls>";

        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_name = String::new();
        let mut tool_args = String::new();
        let mut param1_emitted_before_param2 = false;

        // Feed 1 char at a time to simulate token-by-token streaming!
        let param2_pos = full.find("\"days\"").unwrap();
        let mut offset = 0usize;
        for ch in full.chars() {
            let s = ch.to_string();
            offset += s.len();
            for ev in fsm.push_text(&s) {
                match ev {
                    StreamEvent::Reasoning(r) => reasoning.push_str(&r),
                    StreamEvent::Content(c) => content.push_str(&c),
                    StreamEvent::ToolCallStart { name, .. } => tool_name = name,
                    StreamEvent::ToolCallArguments {
                        arguments_delta, ..
                    } => {
                        tool_args.push_str(&arguments_delta);
                        if offset < param2_pos && tool_args.contains("\"city\": \"Tokyo\"") {
                            param1_emitted_before_param2 = true;
                        }
                    }
                }
            }
        }
        let _ = fsm.finish();
        assert_eq!(reasoning, "step1");
        assert_eq!(content, "Running lookup");
        assert_eq!(tool_name, "get_weather");
        assert!(param1_emitted_before_param2, "param1 MUST flush before param2 arrives!");
        let parsed: serde_json::Value = serde_json::from_str(&tool_args).unwrap();
        assert_eq!(parsed["city"], "Tokyo");
        assert_eq!(parsed["days"], 3);
    }
}
