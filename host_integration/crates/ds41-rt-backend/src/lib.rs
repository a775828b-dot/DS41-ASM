//! In-process C-ABI Bare Runtime Backend (`libds41_rt_backend.so`) implementing
//! `ds41_rt_*` (`include/ds41_asm_abi.h` Section 10) for `ds41-asm-server`.
//!
//! Zero HTTP hop, zero second process, zero Python/Cargo/rustc runtime dependency.

use flare_helios::frontend::images::{ImageDescription, ImageInput, ImageProcessor, ImageSource, RgbImage};
use flare_helios::frontend::{Frontend, RenderedPrompt};
use flare_helios::model::{ModelConfig, SamplingParameters};
use flare_helios::output::Termination;
use flare_helios::runtime_core::{LoadOptions, NativeModel, Publisher, VerifiedCore};
use flare_helios::server::{Bootstrap, GenerationEvent, ModelRuntime, Prompt};
use flare_helios::startup::StartupProgress;
use serde_json::json;
use std::ffi::{CStr, CString};
use std::fs::File;
use std::io::Read;
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use xflare_cpu::mailbox::{MAILBOX_ABI_VERSION, MAILBOX_ALLOC_BYTES, XFlareMailbox};
use xflare_cpu::{HostExpertEngine, MailboxServeConfig};

const DS41_OK: c_int = 0;
const DS41_ERR_INVALID_ARG: c_int = -1;
const DS41_ERR_CUDA: c_int = -2;

const DS41_RT_EV_FIRST_TOKEN: u32 = 1;
const DS41_RT_EV_TOKEN: u32 = 2;
const DS41_RT_EV_FINISHED: u32 = 3;
const DS41_RT_EV_ERROR: u32 = 4;

const DS41_RT_FINISH_STOP: u32 = 0;
const DS41_RT_FINISH_LENGTH: u32 = 1;
const DS41_RT_FINISH_ERROR: u32 = 3;

#[repr(C)]
pub struct Ds41RtConfig {
    pub abi_version: u32,
    pub core_dir: *const c_char,
    pub pool_manifest: *const c_char,
    pub seed_profile: *const c_char,
    pub model_dir: *const c_char,
    pub served_model: *const c_char,
    pub rest_repo_dir: *const c_char,
    pub hot_slots: i32,
    pub lanes_per_node: i32,
    pub prestash_k: i32,
    pub dyn_swaps: i32,
    pub engram_cache_gib: i32,
    pub engram_workers: i32,
    pub host_kv_gib: i32,
    pub enable_vision: i32,
    pub no_warmup: i32,
    pub flags: u32,
}

#[repr(C)]
pub struct Ds41RtImageInput {
    pub raw_bytes: *const u8,
    pub raw_len: usize,
    pub mime_type: *const c_char,
    pub rgb_bytes: *const u8,
    pub width: u32,
    pub height: u32,
    pub sentinel_id: [u8; 32],
    pub placeholder_pos: u32,
}

#[repr(C)]
pub struct Ds41RtRequest {
    pub prompt_tokens: *const u32,
    pub num_prompt_tokens: usize,
    pub message_boundaries: *const u64,
    pub num_message_boundaries: usize,
    pub images: *const Ds41RtImageInput,
    pub num_images: usize,
    pub max_new_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub top_logprobs: i32,
    pub want_logprobs: u8,
    pub ignore_eos: u8,
    pub is_thinking: u8,
    pub reserved: u8,
    pub cache_salt: *const c_char,
}

#[repr(C)]
pub struct Ds41RtEvent {
    pub kind: u32,
    pub token_id: u32,
    pub logprob: f32,
    pub reused_prompt_tokens: u64,
    pub ts_ns: u64,
    pub finish_reason: u32,
    pub generated_tokens: u32,
    pub error_msg: *const c_char,
}

pub type Ds41RtEventCb = unsafe extern "C" fn(*mut c_void, *const Ds41RtEvent) -> c_int;

struct NumaInterleaveGuard {
    active: bool,
}
impl NumaInterleaveGuard {
    const MPOL_DEFAULT: libc::c_int = 0;
    const MPOL_INTERLEAVE: libc::c_int = 3;
    const SYS_SET_MEMPOLICY: libc::c_long = 238;
    fn activate(phys_node_ids: &[usize]) -> Self {
        if phys_node_ids.len() < 2 {
            return Self { active: false };
        }
        let mask: u64 = xflare_cpu::build_phys_numa_mask(phys_node_ids, true);
        let rc = unsafe {
            libc::syscall(
                Self::SYS_SET_MEMPOLICY,
                Self::MPOL_INTERLEAVE,
                &mask as *const u64,
                64usize,
            )
        };
        Self { active: rc == 0 }
    }
}
impl Drop for NumaInterleaveGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            unsafe {
                let _ = libc::syscall(
                    Self::SYS_SET_MEMPOLICY,
                    Self::MPOL_DEFAULT,
                    std::ptr::null::<u64>(),
                    0usize,
                );
            }
        }
    }
}

struct CpuThreadGuard {
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}
impl CpuThreadGuard {
    fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
impl Drop for CpuThreadGuard {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

pub struct Ds41RtHandle {
    tokio_rt: tokio::runtime::Runtime,
    runtime: Arc<ModelRuntime>,
    model_cfg: ModelConfig,
    frontend: Arc<Frontend>,
    images: Option<Arc<ImageProcessor>>,
    core_dir: String,
    vision_enabled: bool,
    boot_elapsed_s: f64,
    // Drop order: runtime -> cpu_guard -> owner (NativeModel CUDA context outlives worker!)
    cpu_guard: CpuThreadGuard,
    _owner: NativeModel,
}

unsafe fn opt_cstr(p: *const c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    let s = unsafe { CStr::from_ptr(p) }.to_str().ok()?.trim();
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

fn load_publishers() -> Result<Vec<Publisher>, String> {
    let mut out = flare_helios::runtime_core::embedded_publishers().unwrap_or_default();
    let mut cands = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".config/flare/development-publisher.json");
        if p.is_file() {
            cands.push(p);
        }
    }
    // Also fallback to explicit DS41_PUBLISHER_KEY_FILE when env -i clears HOME!
    if let Ok(p) = std::env::var("DS41_PUBLISHER_KEY_FILE") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            cands.push(pb);
        }
    }
    // Fallback to known user home if HOME was stripped by `env -i`
    if cands.is_empty() {
        if let Ok(pw) = unsafe {
            let uid = libc::geteuid();
            let pwd = libc::getpwuid(uid);
            if !pwd.is_null() && !(*pwd).pw_dir.is_null() {
                CStr::from_ptr((*pwd).pw_dir).to_str().map(|s| s.to_string()).map_err(|_| ())
            } else {
                Err(())
            }
        } {
            let p = PathBuf::from(pw).join(".config/flare/development-publisher.json");
            if p.is_file() {
                cands.push(p);
            }
        }
    }
    for p in cands {
        let mut bytes = Vec::new();
        File::open(&p)
            .and_then(|mut f| f.read_to_end(&mut bytes))
            .map_err(|e| format!("read publisher {}: {e}", p.display()))?;
        let parsed: Vec<Publisher> =
            serde_json::from_slice(&bytes).map_err(|e| format!("parse publisher: {e}"))?;
        out.extend(parsed);
    }
    Ok(out)
}

fn find_mailbox_buffer(buffers: &[(&str, usize)]) -> Result<(usize, bool), String> {
    let min_bytes = XFlareMailbox::byte_size();
    for (idx, (name, _)) in buffers.iter().enumerate() {
        if *name == "xflare_mailbox" {
            return Ok((idx, false));
        }
    }
    for (idx, (name, nbytes)) in buffers.iter().enumerate() {
        if *name == "host-0" && *nbytes >= min_bytes {
            return Ok((idx, true));
        }
    }
    for (idx, (name, nbytes)) in buffers.iter().enumerate() {
        if name.starts_with("host-") && *nbytes == MAILBOX_ALLOC_BYTES {
            return Ok((idx, true));
        }
    }
    Err("Core manifest missing xflare_mailbox Mapped-Host buffer".to_string())
}

fn find_stage_slab(buffers: &[(&str, usize)], used_fb: bool) -> Option<usize> {
    for (idx, (name, _)) in buffers.iter().enumerate() {
        if *name == "xflare_stage_slab" {
            return Some(idx);
        }
    }
    if used_fb {
        for (idx, (name, _)) in buffers.iter().enumerate() {
            if *name == "host-1" {
                return Some(idx);
            }
        }
    }
    None
}

fn parse_u16_matrix(val: &serde_json::Value, key: &str) -> Option<Vec<Vec<u16>>> {
    let arr = val.get(key)?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for row in arr {
        let r = row.as_array()?;
        let mut v = Vec::with_capacity(r.len());
        for x in r {
            v.push(x.as_u64()? as u16);
        }
        out.push(v);
    }
    Some(out)
}

fn open_impl(cfg: &Ds41RtConfig) -> Result<Box<Ds41RtHandle>, String> {
    let t_boot = Instant::now();
    let core_dir = unsafe { opt_cstr(cfg.core_dir) }.ok_or("missing core_dir")?;
    let pool_manifest = unsafe { opt_cstr(cfg.pool_manifest) };
    let seed_profile = unsafe { opt_cstr(cfg.seed_profile) }.map(PathBuf::from);
    let served_model =
        unsafe { opt_cstr(cfg.served_model) }.unwrap_or_else(|| "DeepSeek-V4.1-Flash-1214".into());
    if let Some(repo) = unsafe { opt_cstr(cfg.rest_repo_dir) } {
        unsafe { std::env::set_var("DS41_REST_REPO_CORPUS", repo) };
    }

    let core_path = PathBuf::from(&core_dir);
    let publishers = load_publishers()?;
    let verified = VerifiedCore::open(&core_path, &publishers, Some(0))
        .map_err(|e| format!("VerifiedCore::open failed: {e}"))?;
    let ns = verified.publisher().namespace.clone();
    let authorized = verified
        .authorize(&ns, false)
        .map_err(|e| format!("authorize core failed: {e}"))?;

    let host_topo = xflare_cpu::NumaTopology::detect();
    let numa_guard = NumaInterleaveGuard::activate(&host_topo.phys_node_ids);

    let cpu_stop = Arc::new(AtomicBool::new(false));
    let mb_addr_slot = Arc::new(AtomicUsize::new(0));
    let stage_addr_slot = Arc::new(AtomicUsize::new(0));
    let stage_nbytes_slot = Arc::new(AtomicUsize::new(0));
    let cuda_ctx_slot = Arc::new(AtomicUsize::new(0));
    let cuda_ready_flag = Arc::new(AtomicBool::new(false));
    let pool_ready = Arc::new(AtomicBool::new(false));
    let pool_failed = Arc::new(AtomicBool::new(false));

    let hot_slots = cfg.hot_slots.max(1) as usize;
    let lanes_per_node = cfg.lanes_per_node.max(1) as usize;
    let prestash_k = cfg.prestash_k.max(0) as usize;
    let dyn_swaps = cfg.dyn_swaps.max(0) as usize;
    let engram_cache_gib = cfg.engram_cache_gib.max(0) as f64;
    let engram_workers = cfg.engram_workers.max(1) as usize;
    let host_kv_gib = cfg.host_kv_gib.max(0) as f64;

    let mut cpu_thread: Option<thread::JoinHandle<()>> = None;
    if let Some(pool_p) = pool_manifest.clone() {
        let stop_flag = Arc::clone(&cpu_stop);
        let mb_slot = Arc::clone(&mb_addr_slot);
        let stg_addr = Arc::clone(&stage_addr_slot);
        let stg_len = Arc::clone(&stage_nbytes_slot);
        let ctx_slot = Arc::clone(&cuda_ctx_slot);
        let ctx_ready = Arc::clone(&cuda_ready_flag);
        let ready_flag = Arc::clone(&pool_ready);
        let fail_flag = Arc::clone(&pool_failed);
        let seed_p = seed_profile.clone();
        let core_for_meta = core_path.clone();

        cpu_thread = Some(thread::spawn(move || {
            let mut eff_hot_slots = hot_slots;
            let mut stage_tile = 32usize;
            let mut cpushare_prefill = false;
            let mut parsed_hot: Option<Vec<Vec<u16>>> = None;
            let mut parsed_cold: Option<Vec<Vec<u16>>> = None;
            let hot_init_p = core_for_meta.join("xflare_hot_init.json");
            if let Ok(txt) = std::fs::read_to_string(&hot_init_p) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                    if let Some(hs) = v.get("hot_slots").and_then(|x| x.as_u64()) {
                        if hs > 0 {
                            eff_hot_slots = hs as usize;
                        }
                    }
                    if let Some(st) = v.get("stage_tile_experts").and_then(|x| x.as_u64()) {
                        stage_tile = st as usize;
                    }
                    cpushare_prefill = v
                        .get("cpushare_prefill")
                        .and_then(|x| x.as_bool())
                        .unwrap_or(false);
                    parsed_hot = parse_u16_matrix(&v, "hot_eids");
                    parsed_cold = parse_u16_matrix(&v, "cold_rank_order");
                }
            }
            let tier_cfg = xflare_cpu::xfw::PoolTierConfig {
                vram_exclusive: false,
                hot_slots: eff_hot_slots,
                seed_profile_path: seed_p.clone(),
                explicit_hot_eids: None,
                cold_tail_experts: 0,
                spare_swap_slots_per_layer: 0,
                spare_cold_slots_per_layer: 0,
                node0_reserve_bytes: if host_kv_gib > 0.0 {
                    ((host_kv_gib + 3.0) * (1u64 << 30) as f64) as usize
                } else {
                    0
                },
            };
            match HostExpertEngine::from_xfw_pool_tiered(
                Path::new(&pool_p),
                lanes_per_node,
                false,
                &tier_cfg,
            ) {
                Ok((xfw_manifest, mut engine)) => {
                    eprintln!(
                        "[ds41-rt-backend] Loaded 8-NUMA {} pool ({}L x {}E, lanes={}/node, hot={})",
                        xfw_manifest.format,
                        xfw_manifest.num_layers,
                        xfw_manifest.num_experts,
                        lanes_per_node,
                        eff_hot_slots
                    );
                    ready_flag.store(true, Ordering::Release);
                    while !stop_flag.load(Ordering::Acquire) {
                        let addr = mb_slot.load(Ordering::Acquire);
                        if addr != 0 {
                            let mcfg = MailboxServeConfig {
                                num_layers: xfw_manifest.num_layers,
                                hot_slots: eff_hot_slots,
                                prestash_k,
                                seed_profile_path: seed_p,
                                dump_profile_path: None,
                                stage_slab_addr: stg_addr.load(Ordering::Acquire),
                                stage_slab_nbytes: stg_len.load(Ordering::Acquire),
                                dyn_swaps_per_step: dyn_swaps,
                                cuda_context: ctx_slot.load(Ordering::Acquire),
                                cuda_ready: Some(ctx_ready),
                                tp_world: 1,
                                tp_peers: Vec::new(),
                                rank0_numa_node: None,
                                initial_hot_eids: parsed_hot.clone(),
                                cold_rank_order: parsed_cold.clone(),
                                stage_tile_experts: stage_tile,
                                cpushare_prefill,
                            };
                            let mb = unsafe { &*(addr as *const XFlareMailbox) };
                            engine.serve_mailbox_loop_with_config(mb, &stop_flag, mcfg);
                            break;
                        }
                        thread::sleep(Duration::from_millis(5));
                    }
                }
                Err(e) => {
                    eprintln!("[ds41-rt-backend] FATAL loading pool {}: {e}", pool_p);
                    fail_flag.store(true, Ordering::Release);
                }
            }
        }));
    }

    let mut load_options = LoadOptions::default();
    if engram_cache_gib > 0.0 {
        load_options.embedding_table_cache_bytes =
            Some((engram_cache_gib * (1u64 << 30) as f64) as u64);
    }
    load_options.embedding_table_workers = Some(engram_workers);
    if host_kv_gib > 0.0 {
        load_options.prefix_cache.memory_bytes =
            Some((host_kv_gib * (1u64 << 30) as f64) as u64);
    }
    if let Ok(dt) = std::env::var("DS41_MTP_DRAFT_TOKENS") {
        if let Ok(v) = dt.trim().parse::<usize>() {
            load_options.mtp_draft_tokens = Some(v);
        }
    }
    if let Ok(tb) = std::env::var("DS41_MTP_TOKEN_BUDGET") {
        if let Ok(v) = tb.trim().parse::<usize>() {
            load_options.mtp_verification_token_budget = Some(v);
            eprintln!("[ds41-rt-backend] Set MTP verification token budget: {}", v);
        }
    }

    let progress = StartupProgress::stderr();
    let owner = unsafe { NativeModel::load(authorized, &[0i32], &load_options, &progress) }
        .map_err(|e| format!("NativeModel::load failed: {e}"))?;

    let mut cpu_guard = CpuThreadGuard {
        stop: Arc::clone(&cpu_stop),
        handle: cpu_thread.take(),
    };

    let mut manifests = owner
        .manifests()
        .map_err(|e| format!("owner.manifests() failed: {e}"))?;
    let mut manifest = manifests.remove(0);

    let buf_refs: Vec<(&str, usize)> = manifest
        .buffers
        .iter()
        .map(|b| (b.name.as_str(), b.nbytes))
        .collect();
    let (mb_idx, used_fb) = find_mailbox_buffer(&buf_refs)?;
    let mb_desc = &manifest.buffers[mb_idx];

    if pool_manifest.is_some() {
        while !pool_ready.load(Ordering::Acquire) {
            if pool_failed.load(Ordering::Acquire) {
                cpu_guard.stop_and_join();
                return Err("8-NUMA CPU expert pool load failed".to_string());
            }
            thread::sleep(Duration::from_millis(20));
        }
        if let Some(stg_idx) = find_stage_slab(&buf_refs, used_fb) {
            let stg = &manifest.buffers[stg_idx];
            stage_addr_slot.store(stg.address, Ordering::Release);
            stage_nbytes_slot.store(stg.nbytes, Ordering::Release);
        }
        cuda_ctx_slot.store(manifest.context, Ordering::Release);
        unsafe {
            let mb = &*(mb_desc.address as *const XFlareMailbox);
            mb.init_header();
        }
        mb_addr_slot.store(mb_desc.address, Ordering::Release);
        xflare_cpu::sam::register_global_mailbox_addr(mb_desc.address);
        flare_helios::ds41_m4a_ffi::register_m4b_callbacks(
            xflare_cpu::sam::seed_cached_prefix_tokens,
            xflare_cpu::sam::scheduler_slot_width_info,
        );
        while !cuda_ready_flag.load(Ordering::Acquire) && !cpu_stop.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(5));
        }

        // Apply M4b S=61/63 W4A16TopKSumKernel + Op-2A/2B/2C physical step-time priors
        let force_m1 = std::env::var("DS41_FORCE_M1_EXACT").ok().as_deref() == Some("1");
        let has_wide = manifest
            .graphs
            .iter()
            .any(|g| (g.name.starts_with("speculative") || g.name.starts_with("packed-speculative")) && g.draft_tokens > 0);
        for g in &mut manifest.graphs {
            let is_spec = g.name.starts_with("speculative") || g.name.starts_with("packed-speculative");
            if is_spec || g.name.starts_with("decode") {
                let b = g.batch_capacity;
                let p_usz = g.packed_tokens().max(1);
                if force_m1 && is_spec && g.draft_tokens > 0 {
                    g.estimated_duration_ns = 10_000_000_000u64;
                } else if is_spec && g.draft_tokens == 0 && has_wide && !force_m1 {
                    g.estimated_duration_ns = 500_000_000u64;
                } else if b == 1 && g.draft_tokens > 0 {
                    let m = p_usz as u64;
                    g.estimated_duration_ns = if m <= 4 {
                        17_000_000 + 600_000 * m
                    } else if m <= 6 {
                        19_400_000 + 1_150_000 * (m - 4)
                    } else {
                        21_700_000 + 1_350_000 * (m - 6)
                    };
                }
            }
        }
        if let Ok(spec) = std::env::var("M03_FORCE_EXACT_PACKED") {
            let parts: Vec<&str> = spec.trim().split(':').collect();
            if parts.len() == 2 {
                if let (Ok(tb), Ok(tm)) = (parts[0].parse::<usize>(), parts[1].parse::<usize>()) {
                    for g in &mut manifest.graphs {
                        let is_sp = g.name.starts_with("speculative") || g.name.starts_with("packed-speculative");
                        if is_sp && g.batch_capacity == tb {
                            let p = g.packed_tokens().max(1);
                            if p == tm && ((tm == tb && g.draft_tokens == 0) || (tm > tb && g.draft_tokens > 0)) {
                                g.estimated_duration_ns = 15_000_000;
                            } else {
                                g.estimated_duration_ns = 10_000_000_000;
                            }
                        }
                    }
                    eprintln!("[ds41-rt-backend] Forced exact packed graph b={} M={}", tb, tm);
                }
            }
        }
    }

    let mut config = owner.server_config().clone();
    config["served_names"] = json!([served_model]);
    if let Ok(pol) = std::env::var("DS41_SCHEDULER_POLICY") {
        let p = pol.trim();
        if !p.is_empty() {
            config["scheduler_policy"] = json!(p);
        }
    }
    if let Ok(fw) = std::env::var("DS41_SPEC_FIXED_WIDTH") {
        if let Ok(w) = fw.trim().parse::<usize>() {
            config["speculative_fixed_width"] = json!(w);
        }
    }
    if let Ok(aa) = std::env::var("DS41_ADAPTIVE_ALPHA") {
        if let Ok(a) = aa.trim().parse::<f64>() {
            config["mtp_adaptive_verification_alpha"] = json!(a);
        }
    }
    let bootstrap = Bootstrap::load(&config.to_string(), &manifest)
        .map_err(|e| format!("Bootstrap::load failed: {e}"))?;

    let vision_enabled = bootstrap.model.contract.vision.enabled() && bootstrap.images.is_some();
    let model_cfg = bootstrap.model.clone();
    let frontend = Arc::new(bootstrap.frontend);
    let images = bootstrap.images.map(Arc::new);

    let runtime = Arc::new(
        unsafe {
            ModelRuntime::start(
                manifest,
                bootstrap.model,
                bootstrap.server.queue_capacity,
                bootstrap.server.event_capacity,
                Arc::clone(&frontend),
                None,
                bootstrap.server.scheduling_policy,
            )
        }
        .map_err(|e| format!("ModelRuntime::start failed: {e}"))?,
    );
    runtime.attach_async_transfers(owner.async_transfer_handles());
    drop(numa_guard);

    let tokio_rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| format!("tokio runtime failed: {e}"))?;

    let boot_s = t_boot.elapsed().as_secs_f64();
    eprintln!(
        "[ds41-rt-backend] READY (core={}, vision={}, abi_v={}, boot={:.2}s)",
        core_dir, vision_enabled, MAILBOX_ABI_VERSION, boot_s
    );

    Ok(Box::new(Ds41RtHandle {
        tokio_rt,
        runtime,
        model_cfg,
        frontend,
        images,
        core_dir,
        vision_enabled,
        boot_elapsed_s: boot_s,
        cpu_guard,
        _owner: owner,
    }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ds41_rt_open(
    cfg: *const Ds41RtConfig,
    out_handle: *mut *mut c_void,
) -> c_int {
    if cfg.is_null() || out_handle.is_null() {
        return DS41_ERR_INVALID_ARG;
    }
    unsafe { *out_handle = std::ptr::null_mut() };
    let cfg_ref = unsafe { &*cfg };
    match open_impl(cfg_ref) {
        Ok(h) => {
            unsafe { *out_handle = Box::into_raw(h) as *mut c_void };
            DS41_OK
        }
        Err(e) => {
            eprintln!("[ds41-rt-backend] ds41_rt_open ERROR: {e}");
            DS41_ERR_CUDA
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ds41_rt_self_check(
    handle: *mut c_void,
    out_json: *mut c_char,
    out_cap: usize,
) -> c_int {
    if handle.is_null() || out_json.is_null() || out_cap == 0 {
        return DS41_ERR_INVALID_ARG;
    }
    let h = unsafe { &*(handle as *const Ds41RtHandle) };
    let j = json!({
        "healthy": h.runtime.healthy(),
        "core_dir": h.core_dir,
        "vision_enabled": h.vision_enabled,
        "boot_elapsed_s": h.boot_elapsed_s,
    })
    .to_string();
    write_cstr(&j, out_json, out_cap)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ds41_rt_metrics_json(
    handle: *mut c_void,
    out_json: *mut c_char,
    out_cap: usize,
) -> c_int {
    if handle.is_null() || out_json.is_null() || out_cap == 0 {
        return DS41_ERR_INVALID_ARG;
    }
    let h = unsafe { &*(handle as *const Ds41RtHandle) };
    let mut obj = match h.runtime.telemetry_json() {
        serde_json::Value::Object(m) => m,
        _ => serde_json::Map::new(),
    };
    obj.insert("healthy".to_string(), json!(h.runtime.healthy()));
    obj.insert("vision_enabled".to_string(), json!(h.vision_enabled));
    obj.insert("max_sequence_tokens".to_string(), json!(h.model_cfg.limits.max_sequence_tokens));
    obj.insert("boot_elapsed_s".to_string(), json!(h.boot_elapsed_s));
    let j = serde_json::Value::Object(obj).to_string();
    write_cstr(&j, out_json, out_cap)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ds41_rt_reset_cache(handle: *mut c_void) -> c_int {
    if handle.is_null() {
        return DS41_ERR_INVALID_ARG;
    }
    let h = unsafe { &*(handle as *const Ds41RtHandle) };
    match h.runtime.reset_cache() {
        Ok(_) => DS41_OK,
        Err(e) => {
            eprintln!("[ds41-rt-backend] reset_cache failed: {e}");
            DS41_ERR_CUDA
        }
    }
}

fn adjust_interior_boundaries(
    raw: &[usize],
    expansions: &[(usize, usize)],
    final_len: usize,
    has_bos_chat: bool,
) -> Vec<usize> {
    static TAIL_GUARD_EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let tail_guard_en = *TAIL_GUARD_EN.get_or_init(|| {
        std::env::var("DS41_TAIL_GUARD")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    });
    let ds41_tail_guard = if tail_guard_en {
        final_len.saturating_sub(8)
    } else {
        final_len
    };
    let mut out: Vec<usize> = Vec::with_capacity(raw.len() + 1);
    if has_bos_chat && 1 < ds41_tail_guard {
        out.push(1);
    }
    for &b in raw {
        let mut adj = b;
        for &(orig, add) in expansions {
            if orig < b {
                adj += add;
            }
        }
        if adj > 0 && adj < ds41_tail_guard {
            out.push(adj);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ds41_rt_generate_stream(
    handle: *mut c_void,
    req_ptr: *const Ds41RtRequest,
    cb: Ds41RtEventCb,
    user_ctx: *mut c_void,
) -> c_int {
    if handle.is_null() || req_ptr.is_null() {
        return DS41_ERR_INVALID_ARG;
    }
    let h = unsafe { &*(handle as *const Ds41RtHandle) };
    let req = unsafe { &*req_ptr };
    if req.prompt_tokens.is_null() || req.num_prompt_tokens == 0 {
        return DS41_ERR_INVALID_ARG;
    }

    let prompt_tokens =
        unsafe { std::slice::from_raw_parts(req.prompt_tokens, req.num_prompt_tokens) }.to_vec();
    let boundaries: Vec<usize> = if !req.message_boundaries.is_null() && req.num_message_boundaries > 0
    {
        unsafe { std::slice::from_raw_parts(req.message_boundaries, req.num_message_boundaries) }
            .iter()
            .map(|&b| b as usize)
            .collect()
    } else {
        Vec::new()
    };
    let cache_salt = unsafe { opt_cstr(req.cache_salt) };

    // Build Prompt directly from pre-tokenized tokens + 248-bit (0xFE) image sentinels (ZERO re-tokenize!)
    let prompt_res: Result<(Prompt, u32), String> = (|| {
        let mut sampling = h.model_cfg.sampling_defaults.clone();
        sampling.seed = req.seed;
        sampling.temperature = req.temperature;
        sampling.top_p = req.top_p;
        if req.temperature <= 0.0 {
            // Greedy argmax (T=0 semantics) with unscaled logprobs (temperature=1.0, top_k=1)
            sampling.temperature = 1e-6;
            sampling.top_k = 1;
            sampling.top_p = 1.0;
        }

        if req.num_images > 0 && !req.images.is_null() {
            let proc = h
                .images
                .as_ref()
                .ok_or_else(|| "request includes images but loaded core has vision disabled".to_string())?;
            let raw_imgs = unsafe { std::slice::from_raw_parts(req.images, req.num_images) };
            let mut image_inputs = Vec::with_capacity(raw_imgs.len());
            for im in raw_imgs {
                let w = im.width as usize;
                let hh = im.height as usize;
                let rgb_len = w * hh * 3;
                if im.rgb_bytes.is_null() || rgb_len == 0 {
                    return Err("invalid image RGB buffer".to_string());
                }
                let rgb_vec = unsafe { std::slice::from_raw_parts(im.rgb_bytes, rgb_len) }.to_vec();
                let rgb = RgbImage::new(w, hh, rgb_vec)
                    .map_err(|e| format!("RgbImage::new failed: {e}"))?;
                let geom = proc
                    .geometry(w, hh)
                    .map_err(|e| format!("ImageProcessor::geometry failed: {e}"))?;
                // Use ds41-asm-server's canonical 248-bit (0xFE) blake3 RGB sentinel as ConditioningEvent identity!
                image_inputs.push(ImageInput {
                    description: ImageDescription {
                        identity: proc.semantic_identity(&rgb),
                        width: w,
                        height: hh,
                        geometry: geom,
                    },
                    source: ImageSource::Decoded(Arc::new(rgb)),
                });
            }
            let rendered = RenderedPrompt {
                image_sources: vec![String::new(); raw_imgs.len()],
                image_checkpoint_hints: Vec::new(),
                text: String::new(),
                token_ids: prompt_tokens,
                message_boundaries: boundaries,
                ordinary: Vec::new(),
            };
            let prepared = flare_helios::model::prepare_image_inputs(
                &h.model_cfg,
                &h.frontend,
                Some(proc.as_ref()),
                &rendered,
                image_inputs,
            )
            .map_err(|e| format!("prepare_image_inputs failed: {e}"))?;

            let clean_boundaries = adjust_interior_boundaries(
                &rendered.message_boundaries,
                &prepared.token_expansions,
                prepared.tokens.len(),
                !rendered.message_boundaries.is_empty() && prepared.tokens.first() == Some(&0),
            );
            let expanded_len = prepared.tokens.len() as u32;
            Ok((Prompt::from_m5_parts(
                prepared.tokens,
                clean_boundaries,
                prepared.data,
                prepared.conditioned_inputs,
                prepared.conditioning,
                sampling,
                req.max_new_tokens,
                req.ignore_eos != 0,
                req.want_logprobs != 0,
                cache_salt,
                req.is_thinking != 0,
            ), expanded_len))
        } else {
            let rendered = RenderedPrompt {
                image_sources: Vec::new(),
                image_checkpoint_hints: Vec::new(),
                text: String::new(),
                token_ids: prompt_tokens,
                message_boundaries: boundaries,
                ordinary: Vec::new(),
            };
            let prepared = flare_helios::model::prepare_image_inputs(
                &h.model_cfg,
                &h.frontend,
                h.images.as_deref(),
                &rendered,
                Vec::new(),
            )
            .map_err(|e| format!("prepare_image_inputs(text) failed: {e}"))?;

            let clean_boundaries = adjust_interior_boundaries(
                &rendered.message_boundaries,
                &prepared.token_expansions,
                prepared.tokens.len(),
                !rendered.message_boundaries.is_empty() && prepared.tokens.first() == Some(&0),
            );
            let expanded_len = prepared.tokens.len() as u32;
            Ok((Prompt::from_m5_parts(
                prepared.tokens,
                clean_boundaries,
                prepared.data,
                prepared.conditioned_inputs,
                prepared.conditioning,
                sampling,
                req.max_new_tokens,
                req.ignore_eos != 0,
                req.want_logprobs != 0,
                cache_salt,
                req.is_thinking != 0,
            ), expanded_len))
        }
    })();

    let (prompt, expanded_prompt_len) = match prompt_res {
        Ok(p) => p,
        Err(e) => {
            emit_error(cb, user_ctx, &e);
            return DS41_ERR_INVALID_ARG;
        }
    };

    let mut generation = match h.runtime.generate(prompt) {
        Ok(g) => g,
        Err(e) => {
            emit_error(cb, user_ctx, &format!("runtime.generate failed: {e}"));
            return DS41_ERR_CUDA;
        }
    };

    h.tokio_rt.block_on(async move {
        let mut first_sent = false;
        while let Some(ev) = generation.events.recv().await {
            match ev {
                GenerationEvent::Token(tok_id) => {
                    if !first_sent {
                        first_sent = true;
                        let fev = Ds41RtEvent {
                            kind: DS41_RT_EV_FIRST_TOKEN,
                            token_id: tok_id,
                            logprob: 0.0,
                            reused_prompt_tokens: 0,
                            ts_ns: 0,
                            finish_reason: 0,
                            generated_tokens: 0,
                            error_msg: std::ptr::null(),
                        };
                        let _ = unsafe { cb(user_ctx, &fev) };
                    }
                    let tev = Ds41RtEvent {
                        kind: DS41_RT_EV_TOKEN,
                        token_id: tok_id,
                        logprob: 0.0,
                        reused_prompt_tokens: 0,
                        ts_ns: 0,
                        finish_reason: 0,
                        generated_tokens: 0,
                        error_msg: std::ptr::null(),
                    };
                    if unsafe { cb(user_ctx, &tev) } != 0 {
                        break;
                    }
                }
                GenerationEvent::LogprobToken(lp) => {
                    if !first_sent {
                        first_sent = true;
                        let fev = Ds41RtEvent {
                            kind: DS41_RT_EV_FIRST_TOKEN,
                            token_id: lp.token,
                            logprob: lp.logprob,
                            reused_prompt_tokens: 0,
                            ts_ns: 0,
                            finish_reason: 0,
                            generated_tokens: 0,
                            error_msg: std::ptr::null(),
                        };
                        let _ = unsafe { cb(user_ctx, &fev) };
                    }
                    let tev = Ds41RtEvent {
                        kind: DS41_RT_EV_TOKEN,
                        token_id: lp.token,
                        logprob: lp.logprob,
                        reused_prompt_tokens: 0,
                        ts_ns: 0,
                        finish_reason: 0,
                        generated_tokens: 0,
                        error_msg: std::ptr::null(),
                    };
                    if unsafe { cb(user_ctx, &tev) } != 0 {
                        break;
                    }
                }
                GenerationEvent::Finished {
                    generated_tokens,
                    reused_prompt_tokens,
                    termination,
                    ..
                } => {
                    let fr = match termination {
                        Termination::OutputLimit => DS41_RT_FINISH_LENGTH,
                        Termination::ExecutionError => DS41_RT_FINISH_ERROR,
                        _ => DS41_RT_FINISH_STOP,
                    };
                    let fin = Ds41RtEvent {
                        kind: DS41_RT_EV_FINISHED,
                        token_id: expanded_prompt_len,
                        logprob: 0.0,
                        reused_prompt_tokens,
                        ts_ns: 0,
                        finish_reason: fr,
                        generated_tokens,
                        error_msg: std::ptr::null(),
                    };
                    let _ = unsafe { cb(user_ctx, &fin) };
                    break;
                }
                GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => {
                    emit_error(cb, user_ctx, &e.to_string());
                    break;
                }
                _ => {}
            }
        }
    });

    DS41_OK
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ds41_rt_close(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    let mut boxed = unsafe { Box::from_raw(handle as *mut Ds41RtHandle) };
    let _ = boxed.runtime.close();
    boxed.cpu_guard.stop_and_join();
    drop(boxed);
}

fn emit_error(cb: Ds41RtEventCb, user_ctx: *mut c_void, msg: &str) {
    eprintln!("[ds41-rt-backend] request error: {msg}");
    let cmsg = CString::new(msg).unwrap_or_default();
    let ev = Ds41RtEvent {
        kind: DS41_RT_EV_ERROR,
        token_id: 0,
        logprob: 0.0,
        reused_prompt_tokens: 0,
        ts_ns: 0,
        finish_reason: DS41_RT_FINISH_ERROR,
        generated_tokens: 0,
        error_msg: cmsg.as_ptr(),
    };
    let _ = unsafe { cb(user_ctx, &ev) };
}

fn write_cstr(s: &str, buf: *mut c_char, cap: usize) -> c_int {
    let bytes = s.as_bytes();
    let copy_len = bytes.len().min(cap.saturating_sub(1));
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf as *mut u8, copy_len);
        *buf.add(copy_len) = 0;
    }
    DS41_OK
}
