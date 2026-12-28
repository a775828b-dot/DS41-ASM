// SPDX-License-Identifier: Apache-2.0
//! FFI bridge to `libds41_asm.so` (SM120a / Zen 4 / M1..M4b C ABI) and optional
//! in-process bare-runtime backend driver (`ds41_rt_*`, `include/ds41_asm_abi.h`).

#![allow(dead_code)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::OnceLock;

pub const DS41_M5_ABI_VERSION: u32 = 1;
pub const DS41_RT_EV_FIRST_TOKEN: u32 = 1;
pub const DS41_RT_EV_TOKEN: u32 = 2;
pub const DS41_RT_EV_FINISHED: u32 = 3;
pub const DS41_RT_EV_ERROR: u32 = 4;

pub const DS41_RT_FINISH_STOP: u32 = 0;
pub const DS41_RT_FINISH_LENGTH: u32 = 1;
pub const DS41_RT_FINISH_TOOL_CALLS: u32 = 2;
pub const DS41_RT_FINISH_ERROR: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Ds41HostMemSnapshot {
    pub mem_total_kb: u64,
    pub mem_available_kb: u64,
    pub mlocked_kb: u64,
    pub hugepages_total: u64,
    pub swap_total_kb: u64,
    pub swap_free_kb: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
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
#[derive(Clone, Copy, Debug)]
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
#[derive(Clone, Copy, Debug)]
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
#[derive(Clone, Copy, Debug)]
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

type FnReadHostMem = unsafe extern "C" fn(*mut Ds41HostMemSnapshot) -> c_int;
type FnPrefixCommonBlocks = unsafe extern "C" fn(*const u32, usize, *const u32, usize) -> usize;
type FnFastParseU32 = unsafe extern "C" fn(*const u8, usize, *mut u32, usize, *mut usize) -> c_int;
type FnVramPoolCreate = unsafe extern "C" fn(i32, i32, u64, i32, *mut *mut c_void) -> c_int;
type FnVramPoolDestroy = unsafe extern "C" fn(*mut c_void);
type FnVramPoolEvictions = unsafe extern "C" fn(*const c_void) -> u64;

type FnRtOpen = unsafe extern "C" fn(*const Ds41RtConfig, *mut *mut c_void) -> c_int;
type FnRtSelfCheck = unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> c_int;
type FnRtGenerateStream =
    unsafe extern "C" fn(*mut c_void, *const Ds41RtRequest, Ds41RtEventCb, *mut c_void) -> c_int;
type FnRtMetricsJson = unsafe extern "C" fn(*mut c_void, *mut c_char, usize) -> c_int;
type FnRtResetCache = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnRtClose = unsafe extern "C" fn(*mut c_void);

pub struct AsmLibVtable {
    pub loaded_path: Option<String>,
    read_host_mem: Option<FnReadHostMem>,
    prefix_common_blocks: Option<FnPrefixCommonBlocks>,
    fast_parse_u32: Option<FnFastParseU32>,
    vram_pool_create: Option<FnVramPoolCreate>,
    vram_pool_destroy: Option<FnVramPoolDestroy>,
    vram_pool_evictions: Option<FnVramPoolEvictions>,
}

unsafe impl Send for AsmLibVtable {}
unsafe impl Sync for AsmLibVtable {}

static ASM_VTABLE: OnceLock<AsmLibVtable> = OnceLock::new();

#[cfg(unix)]
unsafe fn dlsym_any(handle: *mut c_void, name: &CStr) -> *mut c_void {
    let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
    if !p.is_null() {
        return p;
    }
    if !handle.is_null() {
        return unsafe { libc::dlsym(handle, name.as_ptr()) };
    }
    std::ptr::null_mut()
}

pub fn asm_lib() -> &'static AsmLibVtable {
    ASM_VTABLE.get_or_init(|| {
        #[cfg(unix)]
        unsafe {
            let probe = libc::dlsym(
                libc::RTLD_DEFAULT,
                c"ds41_m4a_prefix_common_u32_blocks".as_ptr(),
            );
            let mut loaded_path = None;
            let mut handle: *mut c_void = std::ptr::null_mut();
            if !probe.is_null() {
                loaded_path = Some("linked:libds41_asm.so".to_string());
            } else {
                let mut candidates: Vec<String> = Vec::new();
                if let Ok(p) = std::env::var("DS41_ASM_LIB_PATH") {
                    if !p.is_empty() {
                        candidates.push(p);
                    }
                }
                if let Ok(exe) = std::env::current_exe() {
                    if let Some(dir) = exe.parent() {
                        candidates.push(dir.join("libds41_asm.so").to_string_lossy().into_owned());
                        if let Some(p2) = dir.parent() {
                            candidates.push(
                                p2.join("build/libds41_asm.so")
                                    .to_string_lossy()
                                    .into_owned(),
                            );
                        }
                    }
                }
                candidates.push("libds41_asm.so".to_string());
                for cand in candidates {
                    if let Ok(cpath) = CString::new(cand.as_str()) {
                        let h = libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL);
                        if !h.is_null() {
                            handle = h;
                            loaded_path = Some(cand);
                            break;
                        }
                    }
                }
            }
            let s_mem = dlsym_any(handle, c"ds41_read_host_mem_snapshot");
            let s_pref = dlsym_any(handle, c"ds41_m4a_prefix_common_u32_blocks");
            let s_parse = dlsym_any(handle, c"ds41_m4a_fast_parse_u32_tokens");
            let s_vc = dlsym_any(handle, c"ds41_vram_pool_create");
            let s_vd = dlsym_any(handle, c"ds41_vram_pool_destroy");
            let s_ve = dlsym_any(handle, c"ds41_vram_pool_eviction_count");
            AsmLibVtable {
                loaded_path,
                read_host_mem: (!s_mem.is_null()).then(|| std::mem::transmute(s_mem)),
                prefix_common_blocks: (!s_pref.is_null()).then(|| std::mem::transmute(s_pref)),
                fast_parse_u32: (!s_parse.is_null()).then(|| std::mem::transmute(s_parse)),
                vram_pool_create: (!s_vc.is_null()).then(|| std::mem::transmute(s_vc)),
                vram_pool_destroy: (!s_vd.is_null()).then(|| std::mem::transmute(s_vd)),
                vram_pool_evictions: (!s_ve.is_null()).then(|| std::mem::transmute(s_ve)),
            }
        }
        #[cfg(not(unix))]
        {
            AsmLibVtable {
                loaded_path: None,
                read_host_mem: None,
                prefix_common_blocks: None,
                fast_parse_u32: None,
                vram_pool_create: None,
                vram_pool_destroy: None,
                vram_pool_evictions: None,
            }
        }
    })
}

impl AsmLibVtable {
    pub fn is_loaded(&self) -> bool {
        self.prefix_common_blocks.is_some() && self.read_host_mem.is_some()
    }

    pub fn read_host_mem(&self) -> Ds41HostMemSnapshot {
        let mut snap = Ds41HostMemSnapshot::default();
        if let Some(f) = self.read_host_mem {
            if unsafe { f(&mut snap) } == 0 {
                return snap;
            }
        }
        read_proc_meminfo_fallback()
    }

    /// AVX-512 accelerated common u32 prefix block match (`DS41_M4A_PREFIX_BLOCK_TOKENS = 64`).
    pub fn prefix_common_blocks(&self, a: &[u32], b: &[u32]) -> usize {
        if let Some(f) = self.prefix_common_blocks {
            unsafe { f(a.as_ptr(), a.len(), b.as_ptr(), b.len()) }
        } else {
            let n = a.len().min(b.len());
            let mut i = 0usize;
            while i + 64 <= n && a[i..i + 64] == b[i..i + 64] {
                i += 64;
            }
            i / 64
        }
    }

    /// Dry-run probe of bare CUcontext VRAM layout via libds41_asm.so (0 physical allocation).
    pub fn probe_vram_dry_run(&self) -> Result<u64, String> {
        let (Some(create), Some(destroy), Some(evict)) = (
            self.vram_pool_create,
            self.vram_pool_destroy,
            self.vram_pool_evictions,
        ) else {
            return Err("libds41_asm.so VRAM symbols unavailable".to_string());
        };
        let mut pool: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { create(0, 0, 60 * 1024 * 1024, 0, &mut pool) };
        if rc != 0 || pool.is_null() {
            return Err(format!("ds41_vram_pool_create(dry_run) failed rc={rc}"));
        }
        let ev = unsafe { evict(pool) };
        unsafe { destroy(pool) };
        Ok(ev)
    }
}

pub fn read_proc_meminfo_fallback() -> Ds41HostMemSnapshot {
    let mut snap = Ds41HostMemSnapshot::default();
    if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
        for line in txt.lines() {
            let mut parts = line.split_whitespace();
            let Some(k) = parts.next() else { continue };
            let Some(v) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
                continue;
            };
            match k {
                "MemTotal:" => snap.mem_total_kb = v,
                "MemAvailable:" => snap.mem_available_kb = v,
                "Mlocked:" => snap.mlocked_kb = v,
                "HugePages_Total:" => snap.hugepages_total = v,
                "SwapTotal:" => snap.swap_total_kb = v,
                "SwapFree:" => snap.swap_free_kb = v,
                _ => {}
            }
        }
    }
    snap
}

/// In-process native GPU/CPU engine backend loaded via C-ABI (`libds41_rt_backend.so`).
pub struct RuntimeBackend {
    pub lib_path: String,
    _dl_handle: *mut c_void,
    rt_handle: *mut c_void,
    fn_self_check: Option<FnRtSelfCheck>,
    fn_generate: FnRtGenerateStream,
    fn_metrics: Option<FnRtMetricsJson>,
    fn_reset_cache: Option<FnRtResetCache>,
    fn_close: FnRtClose,
}

unsafe impl Send for RuntimeBackend {}
unsafe impl Sync for RuntimeBackend {}

impl RuntimeBackend {
    #[cfg(unix)]
    pub fn open(
        lib_path: &Path,
        core_dir: &str,
        pool_manifest: Option<&str>,
        seed_profile: Option<&str>,
        model_dir: Option<&str>,
        served_model: &str,
        rest_repo_dir: Option<&str>,
        hot_slots: i32,
        lanes_per_node: i32,
        prestash_k: i32,
        dyn_swaps: i32,
        engram_cache_gib: i32,
        engram_workers: i32,
        host_kv_gib: i32,
        enable_vision: bool,
        no_warmup: bool,
    ) -> Result<Self, String> {
        let c_lib = CString::new(lib_path.to_string_lossy().as_ref())
            .map_err(|e| format!("invalid backend lib path: {e}"))?;
        let dl_handle = unsafe { libc::dlopen(c_lib.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if dl_handle.is_null() {
            let err = unsafe {
                let e = libc::dlerror();
                if e.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    CStr::from_ptr(e).to_string_lossy().into_owned()
                }
            };
            return Err(format!("dlopen({}) failed: {err}", lib_path.display()));
        }

        let load_sym = |name: &CStr| -> *mut c_void {
            unsafe { libc::dlsym(dl_handle, name.as_ptr()) }
        };
        let p_open = load_sym(c"ds41_rt_open");
        let p_gen = load_sym(c"ds41_rt_generate_stream");
        let p_close = load_sym(c"ds41_rt_close");
        if p_open.is_null() || p_gen.is_null() || p_close.is_null() {
            return Err(format!(
                "backend {} missing required ds41_rt_* C-ABI symbols",
                lib_path.display()
            ));
        }
        let fn_open: FnRtOpen = unsafe { std::mem::transmute(p_open) };
        let fn_generate: FnRtGenerateStream = unsafe { std::mem::transmute(p_gen) };
        let fn_close: FnRtClose = unsafe { std::mem::transmute(p_close) };
        let p_sc = load_sym(c"ds41_rt_self_check");
        let p_met = load_sym(c"ds41_rt_metrics_json");
        let p_rst = load_sym(c"ds41_rt_reset_cache");

        let c_core = CString::new(core_dir).map_err(|e| e.to_string())?;
        let c_pool = pool_manifest
            .filter(|s| !s.is_empty())
            .map(CString::new)
            .transpose()
            .map_err(|e| e.to_string())?;
        let c_seed = seed_profile
            .filter(|s| !s.is_empty())
            .map(CString::new)
            .transpose()
            .map_err(|e| e.to_string())?;
        let c_model = model_dir
            .filter(|s| !s.is_empty())
            .map(CString::new)
            .transpose()
            .map_err(|e| e.to_string())?;
        let c_served = CString::new(served_model).map_err(|e| e.to_string())?;
        let c_rest = rest_repo_dir
            .filter(|s| !s.is_empty())
            .map(CString::new)
            .transpose()
            .map_err(|e| e.to_string())?;

        let cfg = Ds41RtConfig {
            abi_version: DS41_M5_ABI_VERSION,
            core_dir: c_core.as_ptr(),
            pool_manifest: c_pool.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            seed_profile: c_seed.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            model_dir: c_model.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            served_model: c_served.as_ptr(),
            rest_repo_dir: c_rest.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            hot_slots,
            lanes_per_node,
            prestash_k,
            dyn_swaps,
            engram_cache_gib,
            engram_workers,
            host_kv_gib,
            enable_vision: i32::from(enable_vision),
            no_warmup: i32::from(no_warmup),
            flags: 0,
        };
        let mut rt_handle: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { fn_open(&cfg, &mut rt_handle) };
        if rc != 0 || rt_handle.is_null() {
            return Err(format!("ds41_rt_open failed rc={rc}"));
        }
        Ok(Self {
            lib_path: lib_path.display().to_string(),
            _dl_handle: dl_handle,
            rt_handle,
            fn_self_check: (!p_sc.is_null()).then(|| unsafe { std::mem::transmute(p_sc) }),
            fn_generate,
            fn_metrics: (!p_met.is_null()).then(|| unsafe { std::mem::transmute(p_met) }),
            fn_reset_cache: (!p_rst.is_null()).then(|| unsafe { std::mem::transmute(p_rst) }),
            fn_close,
        })
    }

    pub fn generate_stream(
        &self,
        req: &Ds41RtRequest,
        cb: Ds41RtEventCb,
        user_ctx: *mut c_void,
    ) -> Result<(), String> {
        let rc = unsafe { (self.fn_generate)(self.rt_handle, req, cb, user_ctx) };
        if rc != 0 {
            Err(format!("ds41_rt_generate_stream failed rc={rc}"))
        } else {
            Ok(())
        }
    }

    pub fn metrics_json(&self) -> Option<serde_json::Value> {
        let f = self.fn_metrics?;
        let mut buf = vec![0u8; 64 * 1024];
        let rc = unsafe { f(self.rt_handle, buf.as_mut_ptr() as *mut c_char, buf.len()) };
        if rc != 0 {
            return None;
        }
        let cstr = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) };
        serde_json::from_str(cstr.to_str().ok()?).ok()
    }

    pub fn self_check_json(&self) -> Option<serde_json::Value> {
        let f = self.fn_self_check?;
        let mut buf = vec![0u8; 32 * 1024];
        let rc = unsafe { f(self.rt_handle, buf.as_mut_ptr() as *mut c_char, buf.len()) };
        if rc != 0 {
            return None;
        }
        let cstr = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) };
        serde_json::from_str(cstr.to_str().ok()?).ok()
    }

    pub fn reset_cache(&self) -> Result<(), String> {
        if let Some(f) = self.fn_reset_cache {
            let rc = unsafe { f(self.rt_handle) };
            if rc != 0 {
                return Err(format!("ds41_rt_reset_cache failed rc={rc}"));
            }
        }
        Ok(())
    }
}

impl Drop for RuntimeBackend {
    fn drop(&mut self) {
        if !self.rt_handle.is_null() {
            unsafe { (self.fn_close)(self.rt_handle) };
            self.rt_handle = std::ptr::null_mut();
        }
    }
}
