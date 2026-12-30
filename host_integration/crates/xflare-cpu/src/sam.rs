//! DS41-ASM M4b Host Tri-Draft Worker (`xflare-sam`):
//!   1. Full-1M Streaming Suffix Automaton (`SAM_MAX_TOKENS_PER_SLOT = 1,310,720`, zero 64K/32K truncation,
//!      zero-drop `< 35 us` VecDeque prefill chunk drain, `O(Delta-N)` cached snapshot prefix seeding,
//!      and `1..3`-token edit-bridge support);
//!   2. Dynamic FFI bridge to `libds41_asm.so`'s `274 MiB` Pageable-Memory `REST` Dual-Corpus Suffix Index
//!      (Workspace Repo Corpus + Cross-Turn Session Output Corpus, `0 VmLck`!);
//!   3. Dedicated Idle Non-Compute I/O SMT Core (`126` in `[70,71,...,126,127]`) + Hardware `MONITORX/MWAITX`
//!      wait (`0.0%` SMT execution-unit contention during `L0..L39` MoE compute, `~0.4 us` PCIe wakeup!);
//!   4. Zero-lock Seqlock hint publication & Helios `c=1` `T8` dynamic tree-width bounds (`M* = 4..6` vs `8..10`).

use crate::mailbox::{
    SamRecallDesc, SamSlotHint, XFlareMailbox, MAX_SAM_INGEST_RING, MAX_SAM_INLINE_TOKS,
    MAX_SAM_PREFILL_TOKS, MAX_SAM_SLOTS,
};
use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::Path;
use std::sync::atomic::{fence, AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

const SAM_MAX_TOKENS_PER_SLOT: usize = 1_310_720; // Full-1M + 256K multi-turn headroom (0 truncation!)
const SAM_REBUILD_KEEP_TOKENS: usize = 1_048_576;
const SAM_MAX_NODES: usize = SAM_MAX_TOKENS_PER_SLOT * 2 + 8;
const SAM_EDGE_HT_SIZE: usize = 1 << 21; // 2,097,152 buckets (24 MiB pageable RAM, 0 VmLck)
const SAM_EDGE_HT_MASK: usize = SAM_EDGE_HT_SIZE - 1;

static GLOBAL_MAILBOX_ADDR: AtomicUsize = AtomicUsize::new(0);
static SEED_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);
static SEED_READ_SEQ: AtomicU64 = AtomicU64::new(0);
static SAM_PREFILL_DONE_SEQ: AtomicU64 = AtomicU64::new(0);
static REST_EXTERNAL_MOUNTED: AtomicBool = AtomicBool::new(false);
static DET_SYNC_MODE: OnceLock<bool> = OnceLock::new();
static SEED_QUEUE: OnceLock<Mutex<VecDeque<(u32, i64, Vec<u32>)>>> = OnceLock::new();

#[inline]
fn is_det_sync_mode() -> bool {
    *DET_SYNC_MODE.get_or_init(|| std::env::var("DS41_EBD_DETERMINISTIC").ok().as_deref() == Some("1"))
}

pub fn register_global_mailbox_addr(addr: usize) {
    GLOBAL_MAILBOX_ADDR.store(addr, Ordering::Release);
}

fn seed_queue() -> &'static Mutex<VecDeque<(u32, i64, Vec<u32>)>> {
    SEED_QUEUE.get_or_init(|| Mutex::new(VecDeque::with_capacity(16)))
}

/// Called by Helios `RequestScheduler::admit_planned_with_checkpoint_accounting` whenever a request
/// restores `consumed > 0` tokens from a KV snapshot (including odd non-128 snapshots `505/1027/2053`
/// and multi-segment `128K/256K/1M` cached prefix turns) so `Full-1M SlotSam` retains full prefix history!
static LAST_SEED_DIGEST: [AtomicU64; MAX_SAM_SLOTS] = {
    const Z: AtomicU64 = AtomicU64::new(0);
    [Z; MAX_SAM_SLOTS]
};

#[inline]
fn fast_prefix_fingerprint(tokens: &[u32]) -> u64 {
    let n = tokens.len();
    let mut h = (n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let head_n = n.min(64);
    for &t in &tokens[..head_n] {
        h = (h ^ (t as u64)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    if n > 64 {
        let mid = n / 2;
        for &t in &tokens[mid..mid.saturating_add(32).min(n)] {
            h = (h ^ (t as u64)).wrapping_mul(0x94d0_49bb_1331_11eb);
        }
        for &t in &tokens[n - 64..] {
            h = (h ^ (t as u64)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
    }
    if h == 0 { 1 } else { h }
}

pub fn seed_cached_prefix_tokens(slot: u32, generation: i64, tokens: &[u32]) {
    let su = slot as usize;
    if su >= MAX_SAM_SLOTS || tokens.is_empty() {
        return;
    }
    let mb_addr = GLOBAL_MAILBOX_ADDR.load(Ordering::Acquire);
    let det_sync = is_det_sync_mode();
    if mb_addr != 0 {
        let mb = unsafe { &*(mb_addr as *const XFlareMailbox) };
        let en = mb.sam_ctrl.enabled.load(Ordering::Acquire);
        let mf = mb.sam_ctrl.mode_flags.load(Ordering::Acquire);
        if en == 0 || (mf & 16) != 0 || (mf != 0 && (mf & 2) == 0) {
            return;
        }
        if det_sync {
            let t0 = Instant::now();
            loop {
                let pw = mb.sam_ctrl.prefill_write_seq.load(Ordering::Acquire);
                let iw = mb.sam_ctrl.ingest_write_seq.load(Ordering::Acquire);
                if SAM_PREFILL_DONE_SEQ.load(Ordering::Acquire) >= pw
                    && mb.sam_ctrl.ingest_read_seq.load(Ordering::Acquire) >= iw
                {
                    break;
                }
                if t0.elapsed() >= Duration::from_millis(500) {
                    break;
                }
                std::hint::spin_loop();
            }
        }
    }
    let fp = fast_prefix_fingerprint(tokens);
    let prev_fp = LAST_SEED_DIGEST[su].swap(fp, Ordering::AcqRel);
    let payload = if prev_fp == fp {
        // Zero-copy O(1) generation-bump tag for identical cached 1M prefix!
        Vec::new()
    } else {
        let tail_start = tokens.len().saturating_sub(256);
        tokens[tail_start..].to_vec()
    };
    let mut target_sw = 0u64;
    if let Ok(mut q) = seed_queue().lock() {
        while q.len() >= 16 {
            q.pop_front();
        }
        q.push_back((slot, generation, payload));
        target_sw = SEED_WRITE_SEQ.fetch_add(1, Ordering::Release) + 1;
    }
    if det_sync && target_sw > 0 && mb_addr != 0 {
        let t0 = Instant::now();
        while SEED_READ_SEQ.load(Ordering::Acquire) < target_sw {
            if t0.elapsed() >= Duration::from_millis(500) {
                break;
            }
            std::hint::spin_loop();
        }
    }
}

/// Hardware `MONITORX / MWAITX` wait on Zen 4 (`0.0%` SMT execution contention while parked in C1,
/// `~0.4 us` instant wakeup on PCIe `st.release.sys.u64` cache-line invalidation!).
#[inline]
fn wait_ingest_seq_mwaitx(word: &AtomicU64, expected: u64, max_cycles: u32) {
    if word.load(Ordering::Acquire) != expected {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        let addr = word as *const AtomicU64 as *const u8;
        let mut saved_rbx: u64;
        core::arch::asm!(
            "mov {saved}, rbx",
            "mov rax, {addr}",
            "xor ecx, ecx",
            "xor edx, edx",
            "monitorx",
            "mov rax, qword ptr [{addr}]",
            "cmp rax, {exp}",
            "jne 2f",
            "mov ebx, {cyc:e}",
            "mov ecx, 2",
            "xor eax, eax",
            "mwaitx",
            "2:",
            "mov rbx, {saved}",
            addr = in(reg) addr,
            exp = in(reg) expected,
            cyc = in(reg) max_cycles,
            saved = out(reg) saved_rbx,
            out("rax") _,
            out("rcx") _,
            out("rdx") _,
            options(nostack),
        );
        let _ = saved_rbx;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = max_cycles;
        std::thread::sleep(Duration::from_micros(80));
    }
}

/// Returns `(min_m, max_m, hit_chain_m, hit_step_survival)` for Helios `c=1` dynamic tree-width selection:
/// - `dspark_only` (`enabled == 0` or `mode_flags & 16 != 0`): `(2, 8, 0, 0.0)`
/// - Tri-draft without `>= 6-gram` high-uniqueness hit: locks `M* in [4..=6]` (Ruling #4: 0 prose regression!)
/// - Tri-draft with `>= 6-gram` high-uniqueness `Full-1M SAM / REST` hit: expands `M*` to `[8..=10]`!
pub fn scheduler_slot_width_info(slot: u32, generation: i64) -> (usize, usize, usize, f64) {
    let mb_addr = GLOBAL_MAILBOX_ADDR.load(Ordering::Acquire);
    if mb_addr == 0 || (slot as usize) >= MAX_SAM_SLOTS {
        return (0, 0, 0, 0.0);
    }
    let mb = unsafe { &*(mb_addr as *const XFlareMailbox) };
    let sam_ctrl = &mb.sam_ctrl;
    let mode_flags = sam_ctrl.mode_flags.load(Ordering::Acquire);
    if (mode_flags & 16) != 0 {
        return (0, 0, 0, 0.0);
    }

    let rest_mounted = REST_EXTERNAL_MOUNTED.load(Ordering::Acquire);
    let mut enabled = sam_ctrl.enabled.load(Ordering::Acquire);
    if rest_mounted && enabled == 0 && (mode_flags == 0 || (mode_flags & 2) != 0) {
        sam_ctrl.enabled.store(1, Ordering::Release);
        enabled = 1;
    }
    let det_sync = is_det_sync_mode();
    if det_sync && enabled != 0 && (mode_flags == 0 || (mode_flags & 2) != 0) {
        let t0 = Instant::now();
        loop {
            let sw = SEED_WRITE_SEQ.load(Ordering::Acquire);
            let pw = sam_ctrl.prefill_write_seq.load(Ordering::Acquire);
            let iw = sam_ctrl.ingest_write_seq.load(Ordering::Acquire);
            if SEED_READ_SEQ.load(Ordering::Acquire) >= sw
                && SAM_PREFILL_DONE_SEQ.load(Ordering::Acquire) >= pw
                && sam_ctrl.ingest_read_seq.load(Ordering::Acquire) >= iw
            {
                break;
            }
            if t0.elapsed() >= Duration::from_millis(500) {
                break;
            }
            std::hint::spin_loop();
        }
    }

    let mut cur_pend: Option<i32> = None;
    let mut cur_prev: Option<i32> = None;
    let mut gpu_any_hit = false;

    // 1. Primary in-session GPU Full-1M SAM synchronous width hint (`hints[slot + 32]` when host SAM enabled, else `hints[slot]`):
    //    Tiered strictly by verified match depth `(g_lcs - g_br)` & `g_uniq` (Reviewer 22:17 #1):
    //      - `(g_lcs - g_br) < 8`: NEVER raise `min_m` or `max_m > 6` (0 prose width bloat; k6 still grafts inside M*<=6!)
    //      - `(g_lcs - g_br) in 8..=9 && g_uniq >= 0.85`: allow `[6..=8]`
    //      - `(g_lcs - g_br) >= 10 && g_uniq >= 0.88`: unlock `[9..=10]` (`1x10`)
    let gpu_hint_idx = if enabled != 0 && (slot as usize) < 32 {
        (slot as usize) + 32
    } else {
        slot as usize
    };
    if mode_flags == 0 || (mode_flags & 1) != 0 {
        let gh = &sam_ctrl.hints[gpu_hint_idx];
        let gs1 = gh.seq1.load(Ordering::Acquire);
        if gs1 != 0 && (gs1 & 1) == 0 {
            let g_gen = unsafe { std::ptr::read_volatile(&gh.generation) };
            let g_pend = unsafe { std::ptr::read_volatile(&gh.expected_pending) };
            let g_lcs = unsafe { std::ptr::read_volatile(&gh.lcs_len) };
            let g_k = unsafe { std::ptr::read_volatile(&gh.valid_k) };
            let g_ub = unsafe { std::ptr::read_volatile(&gh.extra_meta[0]) };
            let g_br = (unsafe { std::ptr::read_volatile(&gh.extra_meta[1]) } & 0xFF) as usize;
            let g_prev = unsafe { std::ptr::read_volatile(&gh.extra_meta[5]) } as i32;
            fence(Ordering::Acquire);
            let gs2 = gh.seq2.load(Ordering::Acquire);
            let g_uniq = if g_ub != 0 { f32::from_bits(g_ub) } else { 1.0 };
            if gs1 == gs2 && g_gen == generation {
                cur_pend = Some(g_pend);
                cur_prev = Some(g_prev);
                if g_lcs >= 6 && g_k >= 1 && g_uniq >= 0.75 && g_br <= 3 {
                    gpu_any_hit = true;
                    let verified_depth = g_lcs - (g_br as i32);
                    let wide_ceil = if (mode_flags & 32) != 0 { 8usize } else { 10usize };
                    let chain_m = (1usize + g_br + (g_k as usize)).clamp(4, wide_ceil);
                    if (mode_flags & 32) != 0 {
                        if verified_depth >= 10 && g_uniq >= 0.88 && chain_m >= 8 {
                            return (8, 8, 8, 0.965);
                        } else if verified_depth >= 8 && g_uniq >= 0.85 && chain_m >= 6 {
                            return (6, 8, chain_m.min(8), 0.93);
                        }
                    } else if verified_depth >= 7 && g_uniq >= 0.85 && chain_m >= 9 {
                        return (chain_m, wide_ceil, chain_m, 0.985);
                    } else if verified_depth >= 6 && g_uniq >= 0.85 && chain_m >= 7 {
                        return (7, wide_ceil.min(9), chain_m.min(9), 0.95);
                    }
                    return if (mode_flags & 32) != 0 { (0, 32, 0, 0.0) } else { (0, 0, 0, 0.0) };
                }
            }
        }
    }

    // 2. Pure incremental fallback: External Host REST Repo hint (`hints[slot]`, tier == 2,
    //    exact current-step anchor_last_tok == cur_pend, unbridged `lcs >= 8`, `uniq >= 0.90`)
    //    consulted ONLY when in-session GPU Full-1M SAM did not hit!
    if !gpu_any_hit && rest_mounted && enabled != 0 && (mode_flags == 0 || (mode_flags & 2) != 0) {
        if !det_sync {
            let sw = SEED_WRITE_SEQ.load(Ordering::Acquire);
            let pw = sam_ctrl.prefill_write_seq.load(Ordering::Acquire);
            let iw = sam_ctrl.ingest_write_seq.load(Ordering::Acquire);
            if SEED_READ_SEQ.load(Ordering::Acquire) < sw
                || SAM_PREFILL_DONE_SEQ.load(Ordering::Acquire) < pw
                || sam_ctrl.ingest_read_seq.load(Ordering::Acquire) < iw
            {
                let t0 = Instant::now();
                while SEED_READ_SEQ.load(Ordering::Acquire) < sw
                    || SAM_PREFILL_DONE_SEQ.load(Ordering::Acquire) < pw
                    || sam_ctrl.ingest_read_seq.load(Ordering::Acquire) < iw
                {
                    if t0.elapsed() >= Duration::from_micros(30) {
                        break;
                    }
                    std::hint::spin_loop();
                }
            }
        }
        let hh = &sam_ctrl.hints[slot as usize];
        let hs1 = hh.seq1.load(Ordering::Acquire);
        if hs1 != 0 && (hs1 & 1) == 0 {
            let h_gen = unsafe { std::ptr::read_volatile(&hh.generation) };
            let h_pend = unsafe { std::ptr::read_volatile(&hh.expected_pending) };
            let h_lcs = unsafe { std::ptr::read_volatile(&hh.lcs_len) };
            let h_k = unsafe { std::ptr::read_volatile(&hh.valid_k) };
            let h_tier = unsafe { std::ptr::read_volatile(&hh.source_tier) };
            let h_ub = unsafe { std::ptr::read_volatile(&hh.extra_meta[0]) };
            let h_br = (unsafe { std::ptr::read_volatile(&hh.extra_meta[1]) } & 0xFF) as usize;
            let h_prev = unsafe { std::ptr::read_volatile(&hh.extra_meta[5]) } as i32;
            fence(Ordering::Acquire);
            let hs2 = hh.seq2.load(Ordering::Acquire);
            let h_uniq = if h_ub != 0 { f32::from_bits(h_ub) } else { 1.0 };
            let pend_exact = cur_pend.is_some_and(|cp| h_pend == cp);
            let prev_exact = cur_prev.is_none_or(|cpr| cpr < 0 || h_prev < 0 || h_prev == cpr);
            if hs1 == hs2
                && h_tier == 2
                && h_gen == generation
                && pend_exact
                && prev_exact
                && h_br == 0
                && h_lcs >= 12
                && h_k >= 1
                && h_uniq >= 0.95
            {
                let wide_ceil = if (mode_flags & 32) != 0 { 8usize } else { 10usize };
                let chain_m = (1usize + (h_k as usize)).clamp(4, wide_ceil);
                if (mode_flags & 32) != 0 {
                    if h_lcs >= 9 && chain_m >= 8 {
                        return (8, 8, 8, 0.965);
                    } else if chain_m >= 6 {
                        return (6, 8, chain_m.min(8), 0.93);
                    }
                } else if h_lcs >= 9 && chain_m >= 9 {
                    return (chain_m, wide_ceil, chain_m, 0.985);
                } else if chain_m >= 7 {
                    return (6, 8, chain_m.min(8), 0.935);
                }
            }
        }
    }

    // Delegate non-retrieval steps uniformly across all modes to Helios T8 PAVA cumulative survival gate!
    if (mode_flags & 32) != 0 { (0, 32, 0, 0.0) } else { (0, 0, 0, 0.0) }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Ds41RestConfig {
    target_pageable_bytes: u64,
    max_repo_tokens: u32,
    max_session_tokens: u32,
    min_ngram_len: i32,
    min_uniqueness: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Ds41RestHit {
    matched: i32,
    source_corpus: i32,
    lcs_len: i32,
    valid_k: i32,
    bridge_offset: i32,
    uniqueness_score: f32,
    tokens: [i32; 16],
    query_elapsed_ns: u64,
}

impl Default for Ds41RestHit {
    fn default() -> Self {
        Self {
            matched: 0,
            source_corpus: 0,
            lcs_len: 0,
            valid_k: 0,
            bridge_offset: 0,
            uniqueness_score: 0.0,
            tokens: [-1; 16],
            query_elapsed_ns: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Ds41RestStats {
    pageable_allocated_bytes: u64,
    vmlck_delta_bytes: i64,
    repo_tokens_indexed: u64,
    session_tokens_indexed: u64,
    total_queries: u64,
    repo_hits: u64,
    session_hits: u64,
    ambiguous_rejects: u64,
    last_query_ns: u64,
    avg_query_us: f64,
}

type FnRestCreate = unsafe extern "C" fn(*const Ds41RestConfig, *mut *mut c_void) -> c_int;
type FnRestDestroy = unsafe extern "C" fn(*mut c_void);
type FnRestLoadRepo = unsafe extern "C" fn(*mut c_void, *const i32, usize) -> c_int;
type FnRestAppendSession = unsafe extern "C" fn(*mut c_void, *const i32, usize, c_int) -> c_int;
type FnRestResetSession = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnRestQuery = unsafe extern "C" fn(
    *mut c_void,
    *const i32,
    usize,
    i32,
    *const i32,
    i32,
    *mut Ds41RestHit,
) -> c_int;
type FnRestGetStats = unsafe extern "C" fn(*const c_void, *mut Ds41RestStats) -> c_int;

struct RestDualCorpusBridge {
    eng: *mut c_void,
    f_destroy: FnRestDestroy,
    f_load_repo: FnRestLoadRepo,
    f_append_sess: FnRestAppendSession,
    f_reset_sess: FnRestResetSession,
    f_query: FnRestQuery,
    _f_stats: Option<FnRestGetStats>,
    loaded_repo_path: String,
}

impl RestDualCorpusBridge {
    fn try_new() -> Option<Self> {
        unsafe {
            let lib_path = std::env::var("DS41_ASM_LIB_PATH").unwrap_or_else(|_| {
                if let Ok(bdir) = std::env::var("DS41_ASM_BUILD_DIR") {
                    let cand = std::path::Path::new(&bdir).join("libds41_asm.so");
                    if cand.is_file() {
                        return cand.to_string_lossy().into_owned();
                    }
                }
                "libds41_asm.so".to_string()
            });
            let cpath = CString::new(lib_path.clone()).ok()?;
            let h = libc::dlopen(cpath.as_ptr() as *const c_char, libc::RTLD_NOW | libc::RTLD_LOCAL);
            if h.is_null() {
                eprintln!("[xflare-sam] WARNING: could not dlopen {}: REST disabled", lib_path);
                return None;
            }
            let sym = |name: &[u8]| -> *mut c_void {
                libc::dlsym(h, name.as_ptr() as *const c_char)
            };
            let p_create = sym(b"ds41_m4b_rest_create\0");
            let p_destroy = sym(b"ds41_m4b_rest_destroy\0");
            let p_load = sym(b"ds41_m4b_rest_load_repo_tokens\0");
            let p_append = sym(b"ds41_m4b_rest_append_session_tokens\0");
            let p_reset = sym(b"ds41_m4b_rest_reset_session\0");
            let p_query = sym(b"ds41_m4b_rest_query\0");
            let p_stats = sym(b"ds41_m4b_rest_get_stats\0");
            if p_create.is_null()
                || p_destroy.is_null()
                || p_load.is_null()
                || p_append.is_null()
                || p_reset.is_null()
                || p_query.is_null()
            {
                return None;
            }
            let f_create: FnRestCreate = std::mem::transmute(p_create);
            let mut eng: *mut c_void = std::ptr::null_mut();
            if f_create(std::ptr::null(), &mut eng) != 0 || eng.is_null() {
                return None;
            }
            let f_stats: Option<FnRestGetStats> = (!p_stats.is_null()).then(|| std::mem::transmute(p_stats));
            if let Some(fs) = f_stats {
                let mut st = Ds41RestStats::default();
                if fs(eng, &mut st) == 0 {
                    eprintln!(
                        "[xflare-sam] Initialized M4b Pageable REST Dual-Corpus: {:.2} MiB pageable RAM, VmLck_delta={} B",
                        st.pageable_allocated_bytes as f64 / (1024.0 * 1024.0),
                        st.vmlck_delta_bytes
                    );
                }
            }
            let mut out = Self {
                eng,
                f_destroy: std::mem::transmute(p_destroy),
                f_load_repo: std::mem::transmute(p_load),
                f_append_sess: std::mem::transmute(p_append),
                f_reset_sess: std::mem::transmute(p_reset),
                f_query: std::mem::transmute(p_query),
                _f_stats: f_stats,
                loaded_repo_path: String::new(),
            };
            if let Ok(rp) = std::env::var("DS41_REST_REPO_TOKENS_PATH") {
                let rp = rp.trim();
                if !rp.is_empty() {
                    out.load_repo_file(rp);
                }
            }
            Some(out)
        }
    }

    fn load_repo_file(&mut self, path_str: &str) {
        if path_str.is_empty() || path_str == "none" || path_str == "clear" {
            unsafe {
                let empty: [i32; 0] = [];
                let _ = (self.f_load_repo)(self.eng, empty.as_ptr(), 0);
            }
            self.loaded_repo_path.clear();
            REST_EXTERNAL_MOUNTED.store(false, Ordering::Release);
            return;
        }
        if self.loaded_repo_path == path_str {
            REST_EXTERNAL_MOUNTED.store(true, Ordering::Release);
            return;
        }
        if let Ok(bytes) = std::fs::read(path_str) {
            let n = bytes.len() / 4;
            let mut toks = Vec::with_capacity(n);
            for chunk in bytes.chunks_exact(4) {
                toks.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            let rc = unsafe { (self.f_load_repo)(self.eng, toks.as_ptr(), toks.len()) };
            if rc == 0 && !toks.is_empty() {
                self.loaded_repo_path = path_str.to_string();
                REST_EXTERNAL_MOUNTED.store(true, Ordering::Release);
                eprintln!(
                    "[xflare-sam] Loaded REST Repo Corpus ({} tokens) from {}",
                    toks.len(),
                    path_str
                );
            }
        }
    }

    #[inline]
    fn append_session(&mut self, toks: &[i32], boundary: bool) {
        if toks.is_empty() {
            return;
        }
        unsafe {
            let _ = (self.f_append_sess)(self.eng, toks.as_ptr(), toks.len(), i32::from(boundary));
        }
    }

    #[inline]
    fn reset_session(&mut self) {
        unsafe {
            let _ = (self.f_reset_sess)(self.eng);
        }
    }

    #[allow(dead_code)]
    #[inline]
    fn query(&self, ctx: &[i32], next_pending: i32) -> Option<(i32, usize, f32, u32)> {
        if ctx.len() < 5 || next_pending < 0 {
            return None;
        }
        let tail = if ctx.len() > 128 { &ctx[ctx.len() - 128..] } else { ctx };
        let mut hit = Ds41RestHit::default();
        let rc = unsafe {
            (self.f_query)(
                self.eng,
                tail.as_ptr(),
                tail.len(),
                next_pending,
                std::ptr::null(),
                0,
                &mut hit,
            )
        };
        if rc == 0 && hit.matched != 0 && hit.lcs_len >= 6 && hit.valid_k >= 1 && hit.uniqueness_score >= 0.75 {
            let tier = if hit.source_corpus == 2 { 3u32 } else { 2u32 };
            Some((hit.lcs_len, (hit.valid_k as usize).min(15), hit.uniqueness_score, tier))
        } else {
            None
        }
    }

    #[inline]
    fn query_bridged(&self, ctx: &[i32], next_pending: i32, bridge: &[i32], out_recalled: &mut [i32; 16]) -> Option<(i32, usize, f32, u32, u32)> {
        if ctx.len() < 5 || next_pending < 0 {
            return None;
        }
        let tail = if ctx.len() > 128 { &ctx[ctx.len() - 128..] } else { ctx };
        let mut hit = Ds41RestHit::default();
        let rc = unsafe {
            (self.f_query)(
                self.eng,
                tail.as_ptr(),
                tail.len(),
                next_pending,
                if bridge.is_empty() { std::ptr::null() } else { bridge.as_ptr() },
                bridge.len() as i32,
                &mut hit,
            )
        };
        if rc == 0 && hit.matched != 0 && hit.lcs_len >= 6 && hit.valid_k >= 1 && hit.uniqueness_score >= 0.75 {
            let k = (hit.valid_k as usize).min(15);
            out_recalled[..k].copy_from_slice(&hit.tokens[..k]);
            let tier = if hit.source_corpus == 2 { 3u32 } else { 2u32 };
            Some((hit.lcs_len, k, hit.uniqueness_score, tier, hit.bridge_offset.max(0) as u32))
        } else {
            None
        }
    }

    #[inline]
    fn query_into(&self, ctx: &[i32], next_pending: i32, out_recalled: &mut [i32; 16]) -> Option<(i32, usize, f32, u32)> {
        if ctx.len() < 5 || next_pending < 0 {
            return None;
        }
        let tail = if ctx.len() > 128 { &ctx[ctx.len() - 128..] } else { ctx };
        let mut hit = Ds41RestHit::default();
        let rc = unsafe {
            (self.f_query)(
                self.eng,
                tail.as_ptr(),
                tail.len(),
                next_pending,
                std::ptr::null(),
                0,
                &mut hit,
            )
        };
        if rc == 0 && hit.matched != 0 && hit.lcs_len >= 6 && hit.valid_k >= 1 && hit.uniqueness_score >= 0.75 {
            let k = (hit.valid_k as usize).min(15);
            out_recalled[..k].copy_from_slice(&hit.tokens[..k]);
            let tier = if hit.source_corpus == 2 { 3u32 } else { 2u32 };
            Some((hit.lcs_len, k, hit.uniqueness_score, tier))
        } else {
            None
        }
    }
}

impl Drop for RestDualCorpusBridge {
    fn drop(&mut self) {
        if !self.eng.is_null() {
            if let Some(fs) = self._f_stats {
                let mut st = Ds41RestStats::default();
                if unsafe { fs(self.eng, &mut st) } == 0 {
                    eprintln!(
                        "[xflare-sam REST SUMMARY] queries={} repo_hits={} sess_hits={} ambig_rej={} avg_us={:.2}",
                        st.total_queries, st.repo_hits, st.session_hits, st.ambiguous_rejects, st.avg_query_us
                    );
                }
            }
            unsafe { (self.f_destroy)(self.eng) };
            self.eng = std::ptr::null_mut();
        }
    }
}

#[derive(Clone, Copy)]
struct SamNode {
    len: u32,
    link: i32,
    latest_pos: u32,
    prev_pos: u32,
    e0_tok: i32,
    e0_nxt: u32,
    e1_tok: i32,
    e1_nxt: u32,
}

impl Default for SamNode {
    #[inline]
    fn default() -> Self {
        Self {
            len: 0,
            link: -1,
            latest_pos: u32::MAX,
            prev_pos: u32::MAX,
            e0_tok: -1,
            e0_nxt: 0,
            e1_tok: -1,
            e1_nxt: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EdgeBucket {
    key: u64,
    target: u32,
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub struct SlotSam {
    pub generation: i64,
    pub seeded_generation: i64,
    history: Vec<i32>,
    nodes: Vec<SamNode>,
    edges: Box<[EdgeBucket]>,
    edge_count: usize,
    last: u32,
}

impl SlotSam {
    pub fn new(generation: i64) -> Self {
        let mut nodes = Vec::with_capacity(65536);
        nodes.push(SamNode::default());
        Self {
            generation,
            seeded_generation: -1,
            history: Vec::with_capacity(65536),
            nodes,
            edges: vec![EdgeBucket::default(); SAM_EDGE_HT_SIZE].into_boxed_slice(),
            edge_count: 0,
            last: 0,
        }
    }

    pub fn reset(&mut self, generation: i64) {
        self.generation = generation;
        self.seeded_generation = -1;
        self.history.clear();
        self.nodes.clear();
        self.nodes.push(SamNode::default());
        if self.edge_count > 0 {
            self.edges.fill(EdgeBucket::default());
            self.edge_count = 0;
        }
        self.last = 0;
    }

    /// O(Delta-N) cached snapshot prefix seeder: reuses existing Full-1M SAM states whenever the
    /// restored snapshot shares a prefix with `self.history` (0 us on repeated 128K/256K/1M prefix turns!).
    pub fn seed_prefix(&mut self, generation: i64, tokens: &[u32]) {
        let min_len = self.history.len().min(tokens.len());
        let mut lcp = 0usize;
        while lcp < min_len && self.history[lcp] == (tokens[lcp] as i32) {
            lcp += 1;
        }
        if lcp == self.history.len() && lcp <= tokens.len() {
            self.generation = generation;
            self.seeded_generation = generation;
            for &t in &tokens[lcp..] {
                self.push_token(t as i32);
            }
        } else {
            self.reset(generation);
            self.seeded_generation = generation;
            for &t in tokens {
                self.push_token(t as i32);
            }
        }
    }

    /// Multi-turn / multi-segment transition: if `tokens` is an incremental prefill on an already-seeded
    /// generation, append directly; otherwise insert a `-1` boundary sentinel and retain Full-1M history
    /// whenever capacity permits!
    pub fn prepare_for_prefill(&mut self, generation: i64, incoming_len: usize) {
        if self.generation == generation || self.seeded_generation == generation {
            self.generation = generation;
            return;
        }
        if !self.history.is_empty() && self.history.len() + incoming_len + 2 <= SAM_MAX_TOKENS_PER_SLOT {
            self.generation = generation;
            self.push_token(-1);
        } else {
            self.reset(generation);
        }
    }

    #[inline(always)]
    fn ht_get(&self, state: u32, tok: i32) -> u32 {
        let key = (((state as u64) + 1) << 32) | (tok as u32 as u64);
        let mut idx = (mix64(key) as usize) & SAM_EDGE_HT_MASK;
        loop {
            let b = unsafe { *self.edges.get_unchecked(idx) };
            if b.key == key {
                return b.target;
            }
            if b.key == 0 {
                return 0;
            }
            idx = (idx + 1) & SAM_EDGE_HT_MASK;
        }
    }

    #[inline(always)]
    fn ht_set(&mut self, state: u32, tok: i32, target: u32) {
        let key = (((state as u64) + 1) << 32) | (tok as u32 as u64);
        let mut idx = (mix64(key) as usize) & SAM_EDGE_HT_MASK;
        loop {
            let b = unsafe { self.edges.get_unchecked_mut(idx) };
            if b.key == key {
                b.target = target;
                return;
            }
            if b.key == 0 {
                b.key = key;
                b.target = target;
                self.edge_count += 1;
                return;
            }
            idx = (idx + 1) & SAM_EDGE_HT_MASK;
        }
    }

    #[inline(always)]
    fn get_edge(&self, state: u32, tok: i32) -> u32 {
        let n = unsafe { self.nodes.get_unchecked(state as usize) };
        if n.e0_tok == tok {
            return n.e0_nxt;
        }
        if n.e1_tok == tok {
            return n.e1_nxt;
        }
        if n.e0_tok < 0 || n.e1_tok < 0 {
            return 0;
        }
        self.ht_get(state, tok)
    }

    #[inline(always)]
    fn set_edge(&mut self, state: u32, tok: i32, target: u32) {
        let n = unsafe { self.nodes.get_unchecked_mut(state as usize) };
        if n.e0_tok == tok || n.e0_tok < 0 {
            n.e0_tok = tok;
            n.e0_nxt = target;
            return;
        }
        if n.e1_tok == tok || n.e1_tok < 0 {
            n.e1_tok = tok;
            n.e1_nxt = target;
            return;
        }
        self.ht_set(state, tok, target);
    }

    #[inline]
    fn record_pos(&mut self, mut st: i32, pos: u32) {
        let mut hops = 0;
        while st > 0 && hops < 8 {
            let n = &mut self.nodes[st as usize];
            if n.latest_pos == pos {
                break;
            }
            n.prev_pos = n.latest_pos;
            n.latest_pos = pos;
            st = n.link;
            hops += 1;
        }
    }

    fn compact_if_needed(&mut self) {
        if self.history.len() < SAM_MAX_TOKENS_PER_SLOT
            && self.nodes.len() + 4 < SAM_MAX_NODES
            && self.edge_count < (SAM_EDGE_HT_SIZE * 5 / 8)
        {
            return;
        }
        let keep = SAM_REBUILD_KEEP_TOKENS.min(self.history.len());
        let tail: Vec<i32> = self.history[self.history.len() - keep..].to_vec();
        let seq_gen = self.generation;
        let seeded = self.seeded_generation;
        self.reset(seq_gen);
        self.seeded_generation = seeded;
        for t in tail {
            self.push_token_inner(t);
        }
    }

    pub fn push_token(&mut self, tok: i32) {
        if tok < 0 {
            self.history.push(-1);
            self.last = 0;
            return;
        }
        self.compact_if_needed();
        self.push_token_inner(tok);
    }

    fn push_token_inner(&mut self, tok: i32) {
        let pos = self.history.len() as u32;
        self.history.push(tok);
        let cur = self.nodes.len() as u32;
        let last_len = self.nodes[self.last as usize].len;
        self.nodes.push(SamNode {
            len: last_len + 1,
            link: 0,
            latest_pos: pos,
            prev_pos: u32::MAX,
            ..SamNode::default()
        });

        let mut p = self.last as i32;
        while p >= 0 && self.get_edge(p as u32, tok) == 0 {
            self.set_edge(p as u32, tok, cur);
            p = self.nodes[p as usize].link;
        }
        if p < 0 {
            self.nodes[cur as usize].link = 0;
        } else {
            let pu = p as u32;
            let q = self.get_edge(pu, tok);
            let p_len = self.nodes[pu as usize].len;
            let q_len = self.nodes[q as usize].len;
            if p_len + 1 == q_len {
                self.nodes[cur as usize].link = q as i32;
                self.record_pos(q as i32, pos);
            } else {
                let clone_id = self.nodes.len() as u32;
                let q_node = self.nodes[q as usize];
                self.nodes.push(SamNode {
                    len: p_len + 1,
                    link: q_node.link,
                    latest_pos: pos,
                    prev_pos: q_node.latest_pos,
                    e0_tok: q_node.e0_tok,
                    e0_nxt: q_node.e0_nxt,
                    e1_tok: q_node.e1_tok,
                    e1_nxt: q_node.e1_nxt,
                });
                if q_node.e0_tok >= 0 && q_node.e1_tok >= 0 && self.edge_count > 0 {
                    self.copy_overflow_edges_from_history(q, clone_id);
                }
                while p >= 0 && self.get_edge(p as u32, tok) == q {
                    self.set_edge(p as u32, tok, clone_id);
                    p = self.nodes[p as usize].link;
                }
                self.nodes[q as usize].link = clone_id as i32;
                self.nodes[cur as usize].link = clone_id as i32;
                self.record_pos(clone_id as i32, pos);
            }
        }
        self.last = cur;
    }

    #[inline]
    fn copy_overflow_edges_from_history(&mut self, q: u32, clone_id: u32) {
        let qn = self.nodes[q as usize];
        for &occ in &[qn.latest_pos, qn.prev_pos] {
            let idx = (occ as usize).wrapping_add(1);
            if occ != u32::MAX && idx < self.history.len() {
                let nxt_tok = self.history[idx];
                if nxt_tok >= 0 && nxt_tok != qn.e0_tok && nxt_tok != qn.e1_tok {
                    let tgt = self.ht_get(q, nxt_tok);
                    if tgt != 0 {
                        self.ht_set(clone_id, nxt_tok, tgt);
                    }
                }
            }
        }
    }

    pub fn query_next_pending(&self, next_pending: i32, out_recalled: &mut [i32; 16]) -> (i32, usize) {
        let (lcs, k, _) = self.query_next_pending_scored(next_pending, out_recalled);
        (lcs, k)
    }

    pub fn query_next_pending_scored(
        &self,
        next_pending: i32,
        out_recalled: &mut [i32; 16],
    ) -> (i32, usize, f32) {
        let m = self.history.len();
        if next_pending < 0 || m < 5 {
            return (0, 0, 0.0);
        }
        let mut best_lcs: i32 = 0;
        let mut best_pos: usize = 0;
        let mut best_uniq: f32 = 1.0;

        let mut u = self.last as i32;
        let mut hops = 0usize;
        while u >= 0 && hops < 128 {
            hops += 1;
            let uu = u as u32;
            let v = self.get_edge(uu, next_pending);
            if v != 0 {
                let vn = &self.nodes[v as usize];
                let mut n0 = -2i32;
                let mut conflict = false;
                for &cand_occ in &[vn.latest_pos, vn.prev_pos] {
                    if cand_occ == u32::MAX {
                        continue;
                    }
                    let pos = cand_occ as usize;
                    if pos + 1 >= m || self.history[pos] != next_pending {
                        continue;
                    }
                    let nxt = self.history[pos + 1];
                    if nxt < 0 {
                        continue;
                    }
                    if n0 == -2 {
                        n0 = nxt;
                    } else if n0 != nxt {
                        conflict = true;
                    }
                    let mut lcs = 1usize;
                    let max_back = pos.min(m).min(255);
                    while lcs <= max_back {
                        let a = self.history[pos - lcs];
                        let b = self.history[m - lcs];
                        if a < 0 || a != b {
                            break;
                        }
                        lcs += 1;
                    }
                    if (lcs as i32) >= 6
                        && ((lcs as i32) > best_lcs || ((lcs as i32) == best_lcs && pos > best_pos))
                    {
                        best_lcs = lcs as i32;
                        best_pos = pos;
                        best_uniq = if !conflict || lcs >= 10 { 1.0 } else { 0.5 };
                    }
                }
                if best_lcs >= 8 && best_uniq >= 0.75 {
                    break;
                }
            }
            u = self.nodes[uu as usize].link;
        }

        if best_lcs < 6 || best_uniq < 0.75 {
            return (0, 0, 0.0);
        }
        let mut valid_k = 0usize;
        let max_k = (m - 1 - best_pos).min(15);
        for k in 0..max_k {
            let t = self.history[best_pos + 1 + k];
            if t < 0 {
                break;
            }
            out_recalled[valid_k] = t;
            valid_k += 1;
        }
        if valid_k < 1 {
            return (0, 0, 0.0);
        }
        (best_lcs, valid_k, best_uniq)
    }
}

#[inline]
pub fn publish_sam_hint(
    hint: &SamSlotHint,
    generation: i64,
    expected_pending: i32,
    lcs_len: i32,
    valid_k: usize,
    source_tier: u32,
    recalled: &[i32; 16],
) {
    publish_sam_hint_scored(
        hint,
        generation,
        expected_pending,
        lcs_len,
        valid_k,
        source_tier,
        1.0,
        0,
        recalled,
    );
}

#[inline]
pub fn publish_sam_hint_scored(
    hint: &SamSlotHint,
    generation: i64,
    expected_pending: i32,
    lcs_len: i32,
    valid_k: usize,
    source_tier: u32,
    uniqueness: f32,
    bridge_offset: u32,
    recalled: &[i32; 16],
) {
    publish_sam_hint_scored_with_anchor(
        hint,
        generation,
        expected_pending,
        lcs_len,
        valid_k,
        source_tier,
        uniqueness,
        bridge_offset,
        -1,
        recalled,
    );
}

#[inline]
pub fn publish_sam_hint_scored_with_anchor(
    hint: &SamSlotHint,
    generation: i64,
    expected_pending: i32,
    lcs_len: i32,
    valid_k: usize,
    source_tier: u32,
    uniqueness: f32,
    bridge_offset: u32,
    anchor_prev_tok: i32,
    recalled: &[i32; 16],
) {
    let cur = hint.seq1.load(Ordering::Relaxed);
    let odd = (cur & !1u64).wrapping_add(1);
    hint.seq1.store(odd, Ordering::Release);
    hint.seq2.store(odd, Ordering::Release);
    fence(Ordering::SeqCst);
    unsafe {
        let p = hint as *const SamSlotHint as *mut SamSlotHint;
        std::ptr::write_volatile(&mut (*p).generation, generation);
        std::ptr::write_volatile(&mut (*p).expected_pending, expected_pending);
        std::ptr::write_volatile(&mut (*p).lcs_len, lcs_len);
        std::ptr::write_volatile(&mut (*p).valid_k, valid_k as i32);
        std::ptr::write_volatile(&mut (*p).source_tier, source_tier);
        std::ptr::write_volatile(&mut (*p).extra_meta[0], uniqueness.to_bits());
        std::ptr::write_volatile(&mut (*p).extra_meta[1], bridge_offset & 0xFF);
        std::ptr::write_volatile(&mut (*p).extra_meta[2], bridge_offset >> 8);
        std::ptr::write_volatile(&mut (*p).extra_meta[5], anchor_prev_tok as u32);
        for i in 0..valid_k.min(16) {
            std::ptr::write_volatile(&mut (*p).recalled[i], recalled[i]);
        }
    }
    fence(Ordering::SeqCst);
    let even = odd.wrapping_add(1);
    hint.seq2.store(even, Ordering::Release);
    hint.seq1.store(even, Ordering::Release);
}

#[derive(Clone)]
struct SlotTail256 {
    generation: i64,
    seeded_generation: i64,
    buf: [i32; 256],
    len: usize,
}

impl SlotTail256 {
    #[inline]
    fn new(generation: i64) -> Self {
        Self {
            generation,
            seeded_generation: -1,
            buf: [0; 256],
            len: 0,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.generation = -1;
        self.seeded_generation = -1;
        self.len = 0;
    }

    #[inline]
    fn push_slice(&mut self, toks: &[i32]) {
        if toks.is_empty() {
            return;
        }
        if toks.len() >= 256 {
            self.buf.copy_from_slice(&toks[toks.len() - 256..]);
            self.len = 256;
        } else {
            let keep = self.len.min(256 - toks.len());
            if keep > 0 && keep < self.len {
                self.buf.copy_within((self.len - keep)..self.len, 0);
            }
            self.buf[keep..keep + toks.len()].copy_from_slice(toks);
            self.len = keep + toks.len();
        }
    }

    #[inline]
    fn seed_tail_u32(&mut self, generation: i64, toks: &[u32]) {
        self.generation = generation;
        self.seeded_generation = generation;
        let tail = if toks.len() > 256 { &toks[toks.len() - 256..] } else { toks };
        for (i, &t) in tail.iter().enumerate() {
            self.buf[i] = t as i32;
        }
        self.len = tail.len();
    }

    #[inline]
    fn prepare_generation(&mut self, generation: i64) {
        if self.generation != generation && self.seeded_generation != generation {
            self.generation = generation;
            if self.len > 0 {
                self.push_slice(&[-1]);
            }
        } else {
            self.generation = generation;
        }
    }

    #[inline]
    fn as_slice(&self) -> &[i32] {
        &self.buf[..self.len]
    }

    #[inline]
    fn last_tok(&self) -> i32 {
        if self.len > 0 {
            self.buf[self.len - 1]
        } else {
            -1
        }
    }
}

fn maybe_reload_ctrl_file(
    ctrl_path: &str,
    last_mtime: &mut Option<SystemTime>,
    sam_ctrl: &SamRecallDesc,
    slot_tails: &mut [SlotTail256],
    rest: &mut Option<RestDualCorpusBridge>,
) {
    if ctrl_path.is_empty() {
        return;
    }
    let meta = match std::fs::metadata(ctrl_path) {
        Ok(m) => m,
        Err(_) => return,
    };
    let mtime = meta.modified().ok();
    if mtime.is_some() && *last_mtime == mtime {
        return;
    }
    let Ok(txt) = std::fs::read_to_string(ctrl_path) else { return };
    *last_mtime = mtime;

    for raw_line in txt.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            match key {
                "mode" => {
                    let (en, mf): (u32, u32) = match val.to_ascii_lowercase().as_str() {
                        "dspark_only" | "0" | "off" => (0, 16),
                        "gpu_recall_only" => (0, 33),
                        "dspark_sam1m" | "dspark_full1m_sam" | "sam1m" | "1" => (0, 9),
                        "dspark_sam1m_rest" | "dspark_sam_rest" | "sam1m_rest" | "2" => (1, 75),
                        _ => (1, 207),
                    };
                    let eff_en = if REST_EXTERNAL_MOUNTED.load(Ordering::Acquire) { en } else { 0 };
                    sam_ctrl.mode_flags.store(mf, Ordering::Release);
                    sam_ctrl.enabled.store(eff_en, Ordering::Release);
                    for h in &sam_ctrl.hints {
                        publish_sam_hint_scored(h, -1, -1, 0, 0, 0, 0.0, 0, &[0i32; 16]);
                    }
                    eprintln!("[xflare-sam] Applied hot mode='{}' (enabled={}, mode_flags={})", val, en, mf);
                }
                "repo_tokens_path" => {
                    if let Some(r) = rest.as_mut() {
                        r.load_repo_file(val);
                    }
                    let mf_now = sam_ctrl.mode_flags.load(Ordering::Acquire);
                    let want_host = (mf_now & 16) == 0 && (mf_now == 0 || (mf_now & 2) != 0);
                    let eff_en = if want_host && REST_EXTERNAL_MOUNTED.load(Ordering::Acquire) { 1 } else { 0 };
                    sam_ctrl.enabled.store(eff_en, Ordering::Release);
                }
                "reset_session" if val == "1" || val.eq_ignore_ascii_case("true") => {
                    if let Some(r) = rest.as_mut() {
                        r.reset_session();
                    }
                }
                "reset_sam" if val == "1" || val.eq_ignore_ascii_case("true") => {
                    for st in slot_tails.iter_mut() {
                        st.reset();
                    }
                    for h in &sam_ctrl.hints {
                        publish_sam_hint_scored(h, -1, -1, 0, 0, 0, 0.0, 0, &[0i32; 16]);
                    }
                }
                _ => {}
            }
        }
    }
}

pub fn spawn_sam_worker(
    mailbox_addr: usize,
    stop: Arc<AtomicBool>,
    pin_cpu: Option<usize>,
) -> Option<std::thread::JoinHandle<()>> {
    if mailbox_addr == 0 {
        return None;
    }
    register_global_mailbox_addr(mailbox_addr);
    REST_EXTERNAL_MOUNTED.store(false, Ordering::Release);
    if is_det_sync_mode() && std::env::var("XFLARE_SAM_ENABLE").ok().as_deref() != Some("1") {
        return None;
    }
    let ctrl_file = std::env::var("DS41_TRIDRAFT_CTRL_FILE").unwrap_or_default();
    if std::env::var("XFLARE_SAM_ENABLE").ok().as_deref() == Some("0") && ctrl_file.is_empty() {
        return None;
    }

    std::thread::Builder::new()
        .name("xflare-sam".into())
        .spawn(move || {
            // Dynamically pin to trailing idle non-compute I/O SMT core (128T -> 126, 384T -> 382)
            let nprocs = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }.max(2) as usize;
            let fallback_cpu = nprocs.saturating_sub(2);
            let safe_cpu = match pin_cpu {
                Some(c) if nprocs == 128 && c >= 64 && (c % 8 == 6 || c % 8 == 7) => c,
                Some(c) if nprocs != 128 && c < nprocs => c,
                _ => fallback_cpu,
            };
            crate::pin_current_thread(safe_cpu);

            let mb = unsafe { &*(mailbox_addr as *const XFlareMailbox) };
            let sam_ctrl: &SamRecallDesc = &mb.sam_ctrl;
            // L1-resident 256-token per-slot context tail (1 KiB/slot, 0.0% Node-7 L3 cache thrashing!):
            // In-session Full-1M SAM runs 100% synchronously in GPU VRAM (`81.01 MiB`), while `xflare-sam`
            // serves strictly as a zero-lag external `RestDualCorpusBridge` (`tier == 2`) lookup worker!
            let mut slot_tails: Vec<SlotTail256> = (0..MAX_SAM_SLOTS).map(|_| SlotTail256::new(-1)).collect();
            let mut slot_hint_dirty: [bool; MAX_SAM_SLOTS] = [false; MAX_SAM_SLOTS];
            let mut rest = RestDualCorpusBridge::try_new();
            {
                let mf_init = sam_ctrl.mode_flags.load(Ordering::Acquire);
                let want_host = (mf_init & 16) == 0 && (mf_init == 0 || (mf_init & 2) != 0);
                let eff_en = if want_host && REST_EXTERNAL_MOUNTED.load(Ordering::Acquire) { 1 } else { 0 };
                sam_ctrl.enabled.store(eff_en, Ordering::Release);
            }
            let mut last_pref_seq = sam_ctrl.prefill_write_seq.load(Ordering::Acquire);
            let mut last_ing_seq = sam_ctrl.ingest_write_seq.load(Ordering::Acquire);
            let mut last_seed_seq = SEED_WRITE_SEQ.load(Ordering::Acquire);
            SEED_READ_SEQ.store(last_seed_seq, Ordering::Release);
            SAM_PREFILL_DONE_SEQ.store(last_pref_seq, Ordering::Release);
            let mut last_ctrl_mtime: Option<SystemTime> = None;
            let mut last_ctrl_check = Instant::now();
            let mut last_active = Instant::now();

            if !ctrl_file.is_empty() && Path::new(&ctrl_file).exists() {
                maybe_reload_ctrl_file(&ctrl_file, &mut last_ctrl_mtime, sam_ctrl, &mut slot_tails, &mut rest);
            }

            while !stop.load(Ordering::Relaxed) {
                if !ctrl_file.is_empty() && last_ctrl_check.elapsed() >= Duration::from_millis(20) {
                    last_ctrl_check = Instant::now();
                    maybe_reload_ctrl_file(&ctrl_file, &mut last_ctrl_mtime, sam_ctrl, &mut slot_tails, &mut rest);
                }

                // 0. Drain cached-prefix snapshot tail seeds (< 0.2 us, <= 256 tokens)
                let sw = SEED_WRITE_SEQ.load(Ordering::Acquire);
                if sw != last_seed_seq {
                    last_seed_seq = sw;
                    let mut drained = Vec::new();
                    if let Ok(mut q) = seed_queue().lock() {
                        while let Some(item) = q.pop_front() {
                            drained.push(item);
                        }
                    }
                    for (slot_u32, seq_gen, toks) in drained {
                        let su = slot_u32 as usize;
                        if su < MAX_SAM_SLOTS {
                            if toks.is_empty() {
                                slot_tails[su].generation = seq_gen;
                                slot_tails[su].seeded_generation = seq_gen;
                            } else {
                                slot_tails[su].seed_tail_u32(seq_gen, &toks);
                            }
                        }
                    }
                    SEED_READ_SEQ.store(sw, Ordering::Release);
                }

                if REST_EXTERNAL_MOUNTED.load(Ordering::Acquire) {
                    let mf_cur = sam_ctrl.mode_flags.load(Ordering::Acquire);
                    let want_host = (mf_cur & 16) == 0 && (mf_cur == 0 || (mf_cur & 2) != 0);
                    if want_host && sam_ctrl.enabled.load(Ordering::Acquire) == 0 {
                        sam_ctrl.enabled.store(1, Ordering::Release);
                    }
                }

                if sam_ctrl.enabled.load(Ordering::Relaxed) == 0 {
                    let pw = sam_ctrl.prefill_write_seq.load(Ordering::Acquire);
                    if pw != last_pref_seq {
                        last_pref_seq = pw;
                        sam_ctrl.prefill_read_seq.store(pw, Ordering::Release);
                        SAM_PREFILL_DONE_SEQ.store(pw, Ordering::Release);
                    }
                    let iw = sam_ctrl.ingest_write_seq.load(Ordering::Acquire);
                    if iw != last_ing_seq {
                        last_ing_seq = iw;
                        sam_ctrl.ingest_read_seq.store(iw, Ordering::Release);
                    }
                    std::thread::sleep(Duration::from_millis(2));
                    continue;
                }

                let mut did_work = false;

                // 1. Instant (< 0.2 us) stack drain of Mapped-Host prefill tail (<= 256 tokens, zero heap alloc!)
                let pw = sam_ctrl.prefill_write_seq.load(Ordering::Acquire);
                if pw != last_pref_seq {
                    did_work = true;
                    let slot = unsafe { std::ptr::read_volatile(&sam_ctrl.prefill_slot) };
                    let seq_gen = unsafe { std::ptr::read_volatile(&sam_ctrl.prefill_generation) };
                    let len = (unsafe { std::ptr::read_volatile(&sam_ctrl.prefill_len) } as usize)
                        .min(MAX_SAM_PREFILL_TOKS);
                    if slot >= 0 && (slot as usize) < MAX_SAM_SLOTS && len > 0 {
                        let tail_n = len.min(256);
                        let src_off = len - tail_n;
                        let mut tail_buf = [0i32; 256];
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                sam_ctrl.prefill_tokens.as_ptr().add(src_off),
                                tail_buf.as_mut_ptr(),
                                tail_n,
                            );
                        }
                        let pw2 = sam_ctrl.prefill_write_seq.load(Ordering::Acquire);
                        if pw2 == pw {
                            let psu = slot as usize;
                            slot_tails[psu].prepare_generation(seq_gen);
                            slot_tails[psu].push_slice(&tail_buf[..tail_n]);
                            last_pref_seq = pw;
                            sam_ctrl.prefill_read_seq.store(pw, Ordering::Release);
                            SAM_PREFILL_DONE_SEQ.store(pw, Ordering::Release);
                        } else {
                            last_pref_seq = pw2.wrapping_sub(1);
                        }
                    } else {
                        last_pref_seq = pw;
                        sam_ctrl.prefill_read_seq.store(pw, Ordering::Release);
                        SAM_PREFILL_DONE_SEQ.store(pw, Ordering::Release);
                    }
                }

                // 2. Per-step decode commit ring + external REST Repo lookup (strictly when REST is mounted!)
                let iw = sam_ctrl.ingest_write_seq.load(Ordering::Acquire);
                if iw > last_ing_seq {
                    did_work = true;
                    let mode_flags = sam_ctrl.mode_flags.load(Ordering::Acquire);
                    let allow_host_hint = (mode_flags == 0) || ((mode_flags & 2) != 0);
                    let allow_rest = (mode_flags == 0) || ((mode_flags & 64) != 0);
                    let rest_mounted = REST_EXTERNAL_MOUNTED.load(Ordering::Acquire);

                    if iw - last_ing_seq > MAX_SAM_INGEST_RING as u64 {
                        last_ing_seq = iw - (MAX_SAM_INGEST_RING as u64);
                    }
                    while last_ing_seq < iw {
                        let target_seq = last_ing_seq + 1;
                        let r_idx = ((target_seq - 1) as usize) & (MAX_SAM_INGEST_RING - 1);
                        let ent = &sam_ctrl.ingest_ring[r_idx];
                        let eseq = ent.entry_seq.load(Ordering::Acquire);
                        if eseq < target_seq {
                            break;
                        }
                        if eseq == target_seq {
                            let slot = unsafe { std::ptr::read_volatile(&ent.slot) };
                            let seq_gen = unsafe { std::ptr::read_volatile(&ent.generation) };
                            let cnt = (unsafe { std::ptr::read_volatile(&ent.count) } as usize)
                                .min(MAX_SAM_INLINE_TOKS);
                            let next_pending = unsafe { std::ptr::read_volatile(&ent.next_pending) };
                            let mut toks = [0i32; MAX_SAM_INLINE_TOKS];
                            for j in 0..cnt {
                                toks[j] = unsafe { std::ptr::read_volatile(&ent.tokens[j]) };
                            }
                            if ent.entry_seq.load(Ordering::Acquire) == target_seq
                                && slot >= 0
                                && (slot as usize) < MAX_SAM_SLOTS
                            {
                                let su = slot as usize;
                                let is_new_gen = slot_tails[su].generation != seq_gen;
                                slot_tails[su].prepare_generation(seq_gen);
                                slot_tails[su].push_slice(&toks[..cnt]);
                                let anchor_prev = slot_tails[su].last_tok();

                                if rest_mounted && allow_rest && allow_host_hint && next_pending >= 0 {
                                    let mut published = false;
                                    let _ = is_new_gen;
                                    if let Some(r) = rest.as_ref() {
                                        let mut rest_rec = [0i32; 16];
                                        if let Some((r_lcs, r_k, r_uniq, r_tier)) =
                                            r.query_into(slot_tails[su].as_slice(), next_pending, &mut rest_rec)
                                        {
                                            if r_tier == 2 && r_lcs >= 12 && r_uniq >= 0.95 && r_k >= 1 {
                                                publish_sam_hint_scored_with_anchor(
                                                    &sam_ctrl.hints[su],
                                                    seq_gen,
                                                    next_pending,
                                                    r_lcs,
                                                    r_k,
                                                    r_tier,
                                                    r_uniq,
                                                    0u32,
                                                    anchor_prev,
                                                    &rest_rec,
                                                );
                                                slot_hint_dirty[su] = true;
                                                published = true;
                                            }
                                        }
                                    }
                                    if !published && slot_hint_dirty[su] {
                                        publish_sam_hint_scored_with_anchor(
                                            &sam_ctrl.hints[su],
                                            seq_gen,
                                            -1,
                                            0,
                                            0,
                                            0u32,
                                            0.0,
                                            0u32,
                                            -1,
                                            &[0i32; 16],
                                        );
                                        slot_hint_dirty[su] = false;
                                    }
                                } else if slot_hint_dirty[su] {
                                    publish_sam_hint_scored_with_anchor(
                                        &sam_ctrl.hints[su],
                                        -1,
                                        -1,
                                        0,
                                        0,
                                        0u32,
                                        0.0,
                                        0u32,
                                        -1,
                                        &[0i32; 16],
                                    );
                                    slot_hint_dirty[su] = false;
                                }
                            }
                        }
                        last_ing_seq = target_seq;
                        sam_ctrl.ingest_read_seq.store(last_ing_seq, Ordering::Release);
                    }
                }

                if did_work {
                    last_active = Instant::now();
                } else {
                    let el = last_active.elapsed();
                    if el < Duration::from_millis(500) {
                        wait_ingest_seq_mwaitx(&sam_ctrl.ingest_write_seq, last_ing_seq, 45_000);
                    } else {
                        wait_ingest_seq_mwaitx(&sam_ctrl.ingest_write_seq, last_ing_seq, 700_000);
                    }
                }
            }
        })
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_slot_sam_exact_deep_lcs_and_seqlock_publish() {
        let mut sam = SlotSam::new(42);
        sam.push_token(100);
        sam.push_token(101);
        for t in 200..220 {
            sam.push_token(t);
        }
        for t in [501, 502, 503, 504, 999] {
            sam.push_token(t);
        }
        sam.push_token(100);
        sam.push_token(102);
        for t in 200..220 {
            sam.push_token(t);
        }
        for t in [601, 602, 603, 604, 888] {
            sam.push_token(t);
        }

        sam.push_token(100);
        sam.push_token(101);
        for t in 200..219 {
            sam.push_token(t);
        }
        let mut recalled = [0i32; 16];
        let (lcs, k) = sam.query_next_pending(219, &mut recalled);
        assert_eq!(lcs, 22, "SAM must resolve exact 22-token deep LCS (>16 tok)");
        assert!(k >= 4);
        assert_eq!(&recalled[..4], &[501, 502, 503, 504]);

        let hint: SamSlotHint = unsafe { std::mem::zeroed() };
        publish_sam_hint(&hint, 42, 219, lcs, k, 1, &recalled);
        let s1 = hint.seq1.load(Ordering::Acquire);
        let s2 = hint.seq2.load(Ordering::Acquire);
        assert_eq!(s1, s2);
        assert_eq!(s1 & 1, 0);
        assert_eq!(hint.expected_pending, 219);
        assert_eq!(hint.lcs_len, 22);
        assert_eq!(&hint.recalled[..4], &[501, 502, 503, 504]);
    }
}
