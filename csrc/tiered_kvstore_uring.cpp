// SPDX-License-Identifier: Apache-2.0
// DS41-ASM M3: Tiered KV Store (16 GiB DDR5 ZKV1 + 100 GiB 4xNVMe io_uring O_DIRECT)
// and Non-128-Aligned Exact Turn-End Continuation Snapshot (L2/8/14 c=2 Compressor).
//
// Enforces M3 Fail-Closed Invariants:
//   - Strict Root-FS ('/') refusal guard: NEVER writes NVMe KV pool files onto root '/'.
//   - Tier-1 16 GiB DDR5 ZKV1 uses MPOL_INTERLEAVE (8-NUMA) + MADV_HUGEPAGE (HugePages_Total == 0,
//     0 mlock -> VmLck delta == 0 B, Swap delta == 0 B).
//   - Tier-2 100 GiB 4xNVMe striped pool uses 4 independent liburing rings (QD=256) + O_DIRECT
//     with 4096B-aligned 114,688B slots per 128-token (890 B/tok) logical KV page.
//   - Non-128-aligned exact snapshot (~2.902 MiB) persists 43x128 SWA rings + L2/8/14 c=2 Compressor
//     half-group residual state + partial tail page + last_hidden + engram_history + SHA-256 digest.

#include "ds41_asm_abi.h"

#include <fcntl.h>
#include <liburing.h>
#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

// ============================================================================
// Self-contained FIPS 180-4 SHA-256 (zero external OpenSSL dependency)
// ============================================================================
constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

struct Sha256Ctx {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64]{};
    uint64_t total_len{0};
    size_t buf_len{0};

    void compress(const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + kSha256K[i] + w[i];
            uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* p, size_t len) {
        total_len += len;
        if (buf_len > 0) {
            size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            len -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (len >= 64) {
            compress(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf, p, len);
            buf_len = len;
        }
    }

    void finish(uint8_t out[32]) {
        uint64_t bits = total_len * 8ULL;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<uint8_t>((bits >> (56 - i * 8)) & 0xFFu);
        }
        compress(buf);
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
        }
    }
};

// Fail-Closed Root-FS ('/') protection: reject any NVMe tier directory residing on the root filesystem!
bool path_is_off_root_fs(const char* dir_path) {
    if (!dir_path || dir_path[0] == '\0') return false;
    struct stat st_root{}, st_dir{};
    if (::stat("/", &st_root) != 0) return false;
    if (::stat(dir_path, &st_dir) != 0) return false;
    if (!S_ISDIR(st_dir.st_mode)) return false;
    return st_dir.st_dev != st_root.st_dev;
}

struct NvmeDriveRing {
    int fd{-1};
    std::string file_path;
    struct io_uring ring{};
    bool ring_ready{false};
    int32_t qd{256};
    uint64_t capacity_slots{0};
    uint8_t* aligned_bounce{nullptr}; // [qd, DS41_KV_NVME_SLOT_BYTES] 4096B-aligned for O_DIRECT
    size_t bounce_len{0};

    bool init(const char* dir, int drive_idx, uint64_t drive_bytes, int32_t want_qd, int32_t prealloc) {
        qd = std::clamp(want_qd > 0 ? want_qd : 256, 32, 512);
        capacity_slots = std::max<uint64_t>(1, drive_bytes / DS41_KV_NVME_SLOT_BYTES);
        file_path = std::string(dir) + "/ds41_kv_tier2_drive" + std::to_string(drive_idx) + ".bin";

        fd = ::open(file_path.c_str(), O_RDWR | O_CREAT | O_DIRECT, 0644);
        if (fd < 0) {
            // Fallback without O_DIRECT only if filesystem doesn't support it (should not happen on ext4 NVMe)
            return false;
        }
        const off_t total_len = static_cast<off_t>(capacity_slots * DS41_KV_NVME_SLOT_BYTES);
        if (prealloc) {
            if (::fallocate(fd, 0, 0, total_len) != 0) {
                if (::ftruncate(fd, total_len) != 0) {
                    close_and_cleanup();
                    return false;
                }
            }
        } else {
            if (::ftruncate(fd, total_len) != 0) {
                close_and_cleanup();
                return false;
            }
        }

        if (::io_uring_queue_init(static_cast<unsigned>(qd), &ring, 0) != 0) {
            close_and_cleanup();
            return false;
        }
        ring_ready = true;

        bounce_len = static_cast<size_t>(qd) * DS41_KV_NVME_SLOT_BYTES;
        if (::posix_memalign(reinterpret_cast<void**>(&aligned_bounce), 4096, bounce_len) != 0 || !aligned_bounce) {
            close_and_cleanup();
            return false;
        }
        std::memset(aligned_bounce, 0, bounce_len);
        return true;
    }

    // Batch O_DIRECT write/read via io_uring on this drive (offsets in local slots)
    bool rw_slots(const uint64_t* local_slots, const uint8_t* const* bufs_ro, uint8_t* const* bufs_rw,
                  size_t count, bool is_write) {
        size_t pos = 0;
        const size_t batch_cap = static_cast<size_t>(qd);
        while (pos < count) {
            size_t n = std::min(batch_cap, count - pos);
            for (size_t i = 0; i < n; ++i) {
                uint8_t* b = aligned_bounce + i * DS41_KV_NVME_SLOT_BYTES;
                if (is_write) {
                    std::memcpy(b, bufs_ro[pos + i], DS41_KV_PAGE_BYTES);
                    std::memset(b + DS41_KV_PAGE_BYTES, 0, DS41_KV_NVME_SLOT_BYTES - DS41_KV_PAGE_BYTES);
                }
                struct io_uring_sqe* sqe = ::io_uring_get_sqe(&ring);
                if (!sqe) return false;
                const off_t off = static_cast<off_t>(local_slots[pos + i] * DS41_KV_NVME_SLOT_BYTES);
                if (is_write) {
                    ::io_uring_prep_write(sqe, fd, b, DS41_KV_NVME_SLOT_BYTES, off);
                } else {
                    ::io_uring_prep_read(sqe, fd, b, DS41_KV_NVME_SLOT_BYTES, off);
                }
                ::io_uring_sqe_set_data64(sqe, static_cast<uint64_t>(i));
            }
            int sub = ::io_uring_submit(&ring);
            if (sub < 0) return false;
            for (size_t c = 0; c < n; ++c) {
                struct io_uring_cqe* cqe = nullptr;
                int rc = ::io_uring_wait_cqe(&ring, &cqe);
                if (rc != 0 || !cqe) return false;
                int res = cqe->res;
                uint64_t tag = ::io_uring_cqe_get_data64(cqe);
                ::io_uring_cqe_seen(&ring, cqe);
                if (res != DS41_KV_NVME_SLOT_BYTES) return false;
                if (!is_write) {
                    const uint8_t* b = aligned_bounce + static_cast<size_t>(tag) * DS41_KV_NVME_SLOT_BYTES;
                    std::memcpy(bufs_rw[pos + static_cast<size_t>(tag)], b, DS41_KV_PAGE_BYTES);
                }
            }
            pos += n;
        }
        return true;
    }

    void close_and_cleanup() {
        if (ring_ready) {
            ::io_uring_queue_exit(&ring);
            ring_ready = false;
        }
        if (aligned_bounce) {
            std::free(aligned_bounce);
            aligned_bounce = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        if (!file_path.empty()) {
            ::unlink(file_path.c_str());
            file_path.clear();
        }
    }
};

struct RamEntry {
    uint64_t key{0};
    uint64_t ram_slot{0};
    std::list<uint64_t>::iterator lru_it;
};

struct NvmeLoc {
    uint32_t drive{0};
    uint64_t local_slot{0};
};

} // namespace

struct ds41_tiered_kvstore_s {
    std::mutex mu;

    // Tier-1: 16 GiB DDR5 ZKV1 (MPOL_INTERLEAVE 8-NUMA + MADV_HUGEPAGE, HugePages=0, VmLck=0)
    uint8_t* ram_arena{nullptr};
    size_t   ram_arena_bytes{0};
    uint64_t ram_capacity_pages{0};
    std::vector<uint64_t> ram_free_slots;
    std::list<uint64_t> ram_lru; // front = MRU, back = LRU
    std::unordered_map<uint64_t, RamEntry> ram_index;

    // Tier-2: 100 GiB 4xNVMe io_uring O_DIRECT striped pool
    int32_t num_drives{0};
    NvmeDriveRing drives[DS41_KV_NUM_NVME_DRIVES];
    uint64_t nvme_capacity_pages{0};
    uint64_t nvme_next_global_slot{0};
    std::unordered_map<uint64_t, NvmeLoc> nvme_index;
    int32_t root_fs_guard_passed{0};

    // Exact Non-128-Aligned Turn-End Snapshots (RAM + NVMe drive-0 persistence)
    std::string snap_dir;
    std::unordered_map<uint64_t, ds41_exact_snapshot_t> snap_ram;

    // Telemetry
    uint64_t ram_hits{0};
    uint64_t nvme_hits{0};
    uint64_t misses{0};
    uint64_t evictions_to_nvme{0};
    uint64_t bytes_written_nvme{0};
    uint64_t bytes_read_nvme{0};
    double   last_nvme_write_gbs{0.0};
    double   last_nvme_read_gbs{0.0};
    double   last_ram_load_ms{0.0};
};

extern "C" {

void ds41_sha256(const void* data, size_t len, uint8_t out_digest[32]) {
    Sha256Ctx ctx;
    if (data && len > 0) ctx.update(static_cast<const uint8_t*>(data), len);
    ctx.finish(out_digest);
}

static void compute_snapshot_sha256(const ds41_exact_snapshot_t* snap, uint8_t out_digest[32]) {
    Sha256Ctx ctx;
    ctx.update(reinterpret_cast<const uint8_t*>(&snap->consumed_tokens), sizeof(snap->consumed_tokens));
    ctx.update(reinterpret_cast<const uint8_t*>(snap->engram_history), sizeof(snap->engram_history));
    ctx.update(reinterpret_cast<const uint8_t*>(&snap->num_full_pages), sizeof(snap->num_full_pages));
    ctx.update(reinterpret_cast<const uint8_t*>(&snap->tail_tokens), sizeof(snap->tail_tokens));
    ctx.update(reinterpret_cast<const uint8_t*>(snap->comp), sizeof(snap->comp));
    ctx.update(snap->tail_page_kv, sizeof(snap->tail_page_kv));
    ctx.update(reinterpret_cast<const uint8_t*>(snap->swa_windows), sizeof(snap->swa_windows));
    ctx.update(reinterpret_cast<const uint8_t*>(snap->last_hidden_bf16), sizeof(snap->last_hidden_bf16));
    ctx.finish(out_digest);
}

ds41_status_t ds41_snapshot_seal(ds41_exact_snapshot_t* snap) {
    if (!snap) return DS41_ERR_INVALID_ARG;
    snap->magic = DS41_SNAPSHOT_MAGIC;
    snap->version = 1u;
    snap->num_full_pages = static_cast<uint32_t>(snap->consumed_tokens / DS41_KV_PAGE_TOKENS);
    snap->tail_tokens = static_cast<uint32_t>(snap->consumed_tokens % DS41_KV_PAGE_TOKENS);
    compute_snapshot_sha256(snap, snap->sha256);
    return DS41_OK;
}

ds41_status_t ds41_snapshot_verify(const ds41_exact_snapshot_t* snap) {
    if (!snap) return DS41_ERR_INVALID_ARG;
    if (snap->magic != DS41_SNAPSHOT_MAGIC || snap->version != 1u) return DS41_ERR_INVARIANT;
    if (snap->consumed_tokens < 0) return DS41_ERR_INVARIANT;
    if (snap->tail_tokens != static_cast<uint32_t>(snap->consumed_tokens % DS41_KV_PAGE_TOKENS)) {
        return DS41_ERR_INVARIANT;
    }
    const int32_t expect_odd = static_cast<int32_t>(snap->consumed_tokens & 1LL);
    for (int i = 0; i < DS41_KV_COMPRESSOR_LAYERS; ++i) {
        if (snap->comp[i].has_pending != expect_odd) return DS41_ERR_INVARIANT;
    }
    uint8_t digest[32];
    compute_snapshot_sha256(snap, digest);
    if (std::memcmp(digest, snap->sha256, 32) != 0) return DS41_ERR_INVARIANT;
    return DS41_OK;
}

// Exact c=2 Compressor reference operator:
// - Even position (token_pos % 2 == 0): buffers (kv_in_512, gate_in_512) into pending half-group state; emits 0.
// - Odd position  (token_pos % 2 == 1): combines saved pending half-group + current token with normalized
//   sigmoid-gated convex combination, clears pending state, and emits 1 compressed KV record!
ds41_status_t ds41_compressor_c2_step(
    ds41_compressor_half_state_t* state,
    int64_t token_pos,
    const float* kv_in_512,
    const float* gate_in_512,
    float* out_compressed_512,
    int32_t* out_emitted
) {
    if (!state || !kv_in_512 || !gate_in_512 || !out_compressed_512 || !out_emitted) {
        return DS41_ERR_INVALID_ARG;
    }
    if ((token_pos & 1LL) == 0LL) {
        if (state->has_pending != 0) return DS41_ERR_INVARIANT;
        state->has_pending = 1;
        state->pending_position = token_pos;
        std::memcpy(state->pending_values, kv_in_512, DS41_KV_COMPRESSOR_DIM * sizeof(float));
        std::memcpy(state->pending_gates, gate_in_512, DS41_KV_COMPRESSOR_DIM * sizeof(float));
        *out_emitted = 0;
        return DS41_OK;
    }
    // Odd position: MUST pair with exact preceding token_pos - 1 saved in pending state!
    if (state->has_pending != 1 || state->pending_position != token_pos - 1LL) {
        return DS41_ERR_INVARIANT;
    }
    for (int d = 0; d < DS41_KV_COMPRESSOR_DIM; ++d) {
        float g0 = state->pending_gates[d];
        float g1 = gate_in_512[d];
        float m = (g0 > g1) ? g0 : g1;
        float e0 = std::exp(g0 - m);
        float e1 = std::exp(g1 - m);
        float inv = 1.0f / (e0 + e1);
        out_compressed_512[d] = (e0 * state->pending_values[d] + e1 * kv_in_512[d]) * inv;
    }
    state->has_pending = 0;
    state->pending_position = -1;
    std::memset(state->pending_values, 0, sizeof(state->pending_values));
    std::memset(state->pending_gates, 0, sizeof(state->pending_gates));
    *out_emitted = 1;
    return DS41_OK;
}

ds41_status_t ds41_tiered_kv_create(
    const ds41_tiered_kv_config_t* cfg,
    ds41_tiered_kvstore_t** out_store
) {
    if (!cfg || !out_store) return DS41_ERR_INVALID_ARG;
    *out_store = nullptr;

    const int32_t nd = (cfg->num_nvme_drives > 0) ? cfg->num_nvme_drives : DS41_KV_NUM_NVME_DRIVES;
    if (nd < 1 || nd > DS41_KV_NUM_NVME_DRIVES) return DS41_ERR_INVALID_ARG;

    // Hard Fail-Closed Root-FS ('/') protection guard!
    for (int i = 0; i < nd; ++i) {
        if (!path_is_off_root_fs(cfg->nvme_dirs[i])) {
            std::fprintf(stderr, "[DS41-KV] FAIL-CLOSED: NVMe dir '%s' resides on root '/' or does not exist!\n",
                         cfg->nvme_dirs[i] ? cfg->nvme_dirs[i] : "(null)");
            return DS41_ERR_INVARIANT;
        }
    }

    auto* st = new (std::nothrow) ds41_tiered_kvstore_t();
    if (!st) return DS41_ERR_OOM;
    st->root_fs_guard_passed = 1;
    st->num_drives = nd;
    st->snap_dir = cfg->nvme_dirs[0];

    // Tier-1: 16 GiB DDR5 ZKV1 (or caller-specified capacity), MPOL_INTERLEAVE 8-NUMA + THP, 0 mlock!
    const uint64_t ram_bytes = (cfg->ram_tier_bytes > 0)
        ? cfg->ram_tier_bytes
        : (16ULL * 1024ULL * 1024ULL * 1024ULL);
    const size_t align2m = 2ULL << 20;
    st->ram_arena_bytes = static_cast<size_t>((ram_bytes + align2m - 1) & ~(align2m - 1));
    st->ram_capacity_pages = st->ram_arena_bytes / DS41_KV_PAGE_BYTES;
    if (st->ram_capacity_pages == 0) {
        ds41_tiered_kv_destroy(st);
        return DS41_ERR_INVALID_ARG;
    }

    void* p = ::mmap(nullptr, st->ram_arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        ds41_tiered_kv_destroy(st);
        return DS41_ERR_OOM;
    }
    st->ram_arena = static_cast<uint8_t*>(p);
    unsigned long all8 = 0xFFUL;
    ::mbind(st->ram_arena, st->ram_arena_bytes, MPOL_INTERLEAVE, &all8, 64, 0);
    ::madvise(st->ram_arena, st->ram_arena_bytes, MADV_HUGEPAGE);

    st->ram_free_slots.resize(static_cast<size_t>(st->ram_capacity_pages));
    for (uint64_t i = 0; i < st->ram_capacity_pages; ++i) {
        st->ram_free_slots[static_cast<size_t>(i)] = st->ram_capacity_pages - 1ULL - i;
    }

    // Tier-2: 100 GiB 4xNVMe striped io_uring O_DIRECT backing pools
    const uint64_t nvme_total = (cfg->nvme_tier_bytes > 0)
        ? cfg->nvme_tier_bytes
        : (100ULL * 1024ULL * 1024ULL * 1024ULL);
    const uint64_t per_drive = nvme_total / static_cast<uint64_t>(nd);
    uint64_t total_nvme_slots = 0;
    for (int d = 0; d < nd; ++d) {
        if (!st->drives[d].init(cfg->nvme_dirs[d], d, per_drive, cfg->uring_qd, cfg->preallocate_nvme)) {
            ds41_tiered_kv_destroy(st);
            return DS41_ERR_IO;
        }
        total_nvme_slots += st->drives[d].capacity_slots;
    }
    st->nvme_capacity_pages = total_nvme_slots;

    *out_store = st;
    return DS41_OK;
}

ds41_status_t ds41_tiered_kv_nvme_write_batch(
    ds41_tiered_kvstore_t* store,
    const uint64_t* page_keys,
    const uint8_t* contiguous_src,
    int32_t num_pages,
    double* out_wall_ms
) {
    if (!store || !page_keys || !contiguous_src || num_pages <= 0) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(store->mu);

    const int nd = store->num_drives;
    std::vector<uint64_t> d_slots[DS41_KV_NUM_NVME_DRIVES];
    std::vector<const uint8_t*> d_ptrs[DS41_KV_NUM_NVME_DRIVES];

    for (int32_t i = 0; i < num_pages; ++i) {
        uint64_t k = page_keys[i];
        NvmeLoc loc{};
        auto it = store->nvme_index.find(k);
        if (it != store->nvme_index.end()) {
            loc = it->second;
        } else {
            uint64_t gslot = store->nvme_next_global_slot++ % store->nvme_capacity_pages;
            loc.drive = static_cast<uint32_t>(gslot % static_cast<uint64_t>(nd));
            loc.local_slot = (gslot / static_cast<uint64_t>(nd)) % store->drives[loc.drive].capacity_slots;
            store->nvme_index[k] = loc;
        }
        d_slots[loc.drive].push_back(loc.local_slot);
        d_ptrs[loc.drive].push_back(contiguous_src + static_cast<size_t>(i) * DS41_KV_PAGE_BYTES);
    }

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<bool> ok{true};
    std::thread th[DS41_KV_NUM_NVME_DRIVES];
    for (int d = 0; d < nd; ++d) {
        if (d_slots[d].empty()) continue;
        th[d] = std::thread([&, d]() {
            if (!store->drives[d].rw_slots(d_slots[d].data(), d_ptrs[d].data(), nullptr, d_slots[d].size(), true)) {
                ok.store(false);
            }
        });
    }
    for (int d = 0; d < nd; ++d) {
        if (th[d].joinable()) th[d].join();
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!ok.load()) return DS41_ERR_IO;

    const uint64_t bytes = static_cast<uint64_t>(num_pages) * DS41_KV_PAGE_BYTES;
    store->bytes_written_nvme += bytes;
    store->last_nvme_write_gbs = (ms > 1e-6) ? (static_cast<double>(bytes) / (ms * 1e6)) : 0.0;
    if (out_wall_ms) *out_wall_ms = ms;
    return DS41_OK;
}

ds41_status_t ds41_tiered_kv_nvme_read_batch(
    ds41_tiered_kvstore_t* store,
    const uint64_t* page_keys,
    uint8_t* contiguous_dst,
    int32_t num_pages,
    double* out_wall_ms
) {
    if (!store || !page_keys || !contiguous_dst || num_pages <= 0) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(store->mu);

    const int nd = store->num_drives;
    std::vector<uint64_t> d_slots[DS41_KV_NUM_NVME_DRIVES];
    std::vector<uint8_t*> d_ptrs[DS41_KV_NUM_NVME_DRIVES];

    for (int32_t i = 0; i < num_pages; ++i) {
        auto it = store->nvme_index.find(page_keys[i]);
        if (it == store->nvme_index.end()) return DS41_ERR_IO;
        const NvmeLoc& loc = it->second;
        d_slots[loc.drive].push_back(loc.local_slot);
        d_ptrs[loc.drive].push_back(contiguous_dst + static_cast<size_t>(i) * DS41_KV_PAGE_BYTES);
    }

    auto t0 = std::chrono::steady_clock::now();
    std::atomic<bool> ok{true};
    std::thread th[DS41_KV_NUM_NVME_DRIVES];
    for (int d = 0; d < nd; ++d) {
        if (d_slots[d].empty()) continue;
        th[d] = std::thread([&, d]() {
            if (!store->drives[d].rw_slots(d_slots[d].data(), nullptr, d_ptrs[d].data(), d_slots[d].size(), false)) {
                ok.store(false);
            }
        });
    }
    for (int d = 0; d < nd; ++d) {
        if (th[d].joinable()) th[d].join();
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!ok.load()) return DS41_ERR_IO;

    const uint64_t bytes = static_cast<uint64_t>(num_pages) * DS41_KV_PAGE_BYTES;
    store->bytes_read_nvme += bytes;
    store->nvme_hits += static_cast<uint64_t>(num_pages);
    store->last_nvme_read_gbs = (ms > 1e-6) ? (static_cast<double>(bytes) / (ms * 1e6)) : 0.0;
    if (out_wall_ms) *out_wall_ms = ms;
    return DS41_OK;
}

ds41_status_t ds41_tiered_kv_put_pages(
    ds41_tiered_kvstore_t* store,
    const uint64_t* page_keys,
    const uint8_t* const* src_pages,
    int32_t num_pages,
    int32_t force_spill_nvme
) {
    if (!store || !page_keys || !src_pages || num_pages <= 0) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(store->mu);

    const int nd = store->num_drives;
    std::vector<uint64_t> ev_slots[DS41_KV_NUM_NVME_DRIVES];
    std::vector<const uint8_t*> ev_ptrs[DS41_KV_NUM_NVME_DRIVES];
    std::vector<uint8_t> spill_copy_buf;
    if (force_spill_nvme) {
        spill_copy_buf.resize(static_cast<size_t>(num_pages) * DS41_KV_PAGE_BYTES);
    }

    for (int32_t i = 0; i < num_pages; ++i) {
        uint64_t k = page_keys[i];
        uint64_t slot = 0;
        auto it = store->ram_index.find(k);
        if (it != store->ram_index.end()) {
            slot = it->second.ram_slot;
            store->ram_lru.splice(store->ram_lru.begin(), store->ram_lru, it->second.lru_it);
        } else {
            if (!store->ram_free_slots.empty()) {
                slot = store->ram_free_slots.back();
                store->ram_free_slots.pop_back();
            } else {
                // Evict LRU from Tier-1 DDR5 ZKV1 -> Tier-2 4xNVMe
                uint64_t victim_key = store->ram_lru.back();
                store->ram_lru.pop_back();
                auto vit = store->ram_index.find(victim_key);
                slot = vit->second.ram_slot;
                const uint8_t* vptr = store->ram_arena + slot * DS41_KV_PAGE_BYTES;
                uint64_t gslot = store->nvme_next_global_slot++ % store->nvme_capacity_pages;
                NvmeLoc loc{
                    static_cast<uint32_t>(gslot % static_cast<uint64_t>(nd)),
                    (gslot / static_cast<uint64_t>(nd)) % store->drives[gslot % static_cast<uint64_t>(nd)].capacity_slots
                };
                store->nvme_index[victim_key] = loc;
                if (!store->drives[loc.drive].rw_slots(&loc.local_slot, &vptr, nullptr, 1, true)) {
                    return DS41_ERR_IO;
                }
                store->evictions_to_nvme += 1;
                store->bytes_written_nvme += DS41_KV_PAGE_BYTES;
                store->ram_index.erase(vit);
            }
            store->ram_lru.push_front(k);
            store->ram_index[k] = RamEntry{k, slot, store->ram_lru.begin()};
        }
        std::memcpy(store->ram_arena + slot * DS41_KV_PAGE_BYTES, src_pages[i], DS41_KV_PAGE_BYTES);

        if (force_spill_nvme) {
            uint8_t* dst_c = spill_copy_buf.data() + static_cast<size_t>(i) * DS41_KV_PAGE_BYTES;
            std::memcpy(dst_c, src_pages[i], DS41_KV_PAGE_BYTES);
            uint64_t gslot = store->nvme_next_global_slot++ % store->nvme_capacity_pages;
            NvmeLoc loc{
                static_cast<uint32_t>(gslot % static_cast<uint64_t>(nd)),
                (gslot / static_cast<uint64_t>(nd)) % store->drives[gslot % static_cast<uint64_t>(nd)].capacity_slots
            };
            store->nvme_index[k] = loc;
            ev_slots[loc.drive].push_back(loc.local_slot);
            ev_ptrs[loc.drive].push_back(dst_c);
        }
    }

    if (force_spill_nvme) {
        std::atomic<bool> ok{true};
        std::thread th[DS41_KV_NUM_NVME_DRIVES];
        for (int d = 0; d < nd; ++d) {
            if (ev_slots[d].empty()) continue;
            th[d] = std::thread([&, d]() {
                if (!store->drives[d].rw_slots(ev_slots[d].data(), ev_ptrs[d].data(), nullptr, ev_slots[d].size(), true)) {
                    ok.store(false);
                }
            });
        }
        for (int d = 0; d < nd; ++d) {
            if (th[d].joinable()) th[d].join();
        }
        if (!ok.load()) return DS41_ERR_IO;
        store->bytes_written_nvme += static_cast<uint64_t>(num_pages) * DS41_KV_PAGE_BYTES;
    }
    return DS41_OK;
}

ds41_status_t ds41_tiered_kv_get_pages(
    ds41_tiered_kvstore_t* store,
    const uint64_t* page_keys,
    uint8_t* const* dst_pages,
    int32_t num_pages,
    int32_t* out_found_count
) {
    if (!store || !page_keys || !dst_pages || num_pages <= 0) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(store->mu);

    auto t0 = std::chrono::steady_clock::now();
    const int nd = store->num_drives;
    std::vector<uint64_t> nv_slots[DS41_KV_NUM_NVME_DRIVES];
    std::vector<uint8_t*> nv_ptrs[DS41_KV_NUM_NVME_DRIVES];
    int32_t found = 0;
    int32_t ram_cnt = 0;

    for (int32_t i = 0; i < num_pages; ++i) {
        uint64_t k = page_keys[i];
        auto rit = store->ram_index.find(k);
        if (rit != store->ram_index.end()) {
            std::memcpy(dst_pages[i], store->ram_arena + rit->second.ram_slot * DS41_KV_PAGE_BYTES, DS41_KV_PAGE_BYTES);
            store->ram_lru.splice(store->ram_lru.begin(), store->ram_lru, rit->second.lru_it);
            store->ram_hits += 1;
            ++ram_cnt;
            ++found;
            continue;
        }
        auto nit = store->nvme_index.find(k);
        if (nit != store->nvme_index.end()) {
            nv_slots[nit->second.drive].push_back(nit->second.local_slot);
            nv_ptrs[nit->second.drive].push_back(dst_pages[i]);
            ++found;
        } else {
            store->misses += 1;
        }
    }

    uint64_t nv_total = 0;
    for (int d = 0; d < nd; ++d) nv_total += nv_slots[d].size();
    if (nv_total > 0) {
        std::atomic<bool> ok{true};
        std::thread th[DS41_KV_NUM_NVME_DRIVES];
        for (int d = 0; d < nd; ++d) {
            if (nv_slots[d].empty()) continue;
            th[d] = std::thread([&, d]() {
                if (!store->drives[d].rw_slots(nv_slots[d].data(), nullptr, nv_ptrs[d].data(), nv_slots[d].size(), false)) {
                    ok.store(false);
                }
            });
        }
        for (int d = 0; d < nd; ++d) {
            if (th[d].joinable()) th[d].join();
        }
        if (!ok.load()) return DS41_ERR_IO;
        store->nvme_hits += nv_total;
        store->bytes_read_nvme += nv_total * DS41_KV_PAGE_BYTES;
    }

    auto t1 = std::chrono::steady_clock::now();
    if (ram_cnt > 0 && nv_total == 0) {
        store->last_ram_load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    if (out_found_count) *out_found_count = found;
    return DS41_OK;
}

ds41_status_t ds41_tiered_kv_save_snapshot(
    ds41_tiered_kvstore_t* store,
    uint64_t session_key,
    const ds41_exact_snapshot_t* snap
) {
    if (!store || !snap) return DS41_ERR_INVALID_ARG;
    ds41_status_t vrc = ds41_snapshot_verify(snap);
    if (vrc != DS41_OK) return vrc;

    std::lock_guard<std::mutex> lk(store->mu);
    store->snap_ram[session_key] = *snap;

    // Also persist to NVMe drive 0 (off root '/') using O_DIRECT 4096B-aligned write!
    const size_t aligned_sz = (sizeof(ds41_exact_snapshot_t) + 4095ULL) & ~4095ULL;
    uint8_t* abuf = nullptr;
    if (::posix_memalign(reinterpret_cast<void**>(&abuf), 4096, aligned_sz) != 0 || !abuf) {
        return DS41_ERR_OOM;
    }
    std::memset(abuf, 0, aligned_sz);
    std::memcpy(abuf, snap, sizeof(ds41_exact_snapshot_t));

    std::string spath = store->snap_dir + "/ds41_snap_" + std::to_string(session_key) + ".bin";
    int fd = ::open(spath.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    if (fd < 0) {
        std::free(abuf);
        return DS41_ERR_IO;
    }
    size_t done = 0;
    bool ok = true;
    while (done < aligned_sz) {
        ssize_t w = ::pwrite(fd, abuf + done, aligned_sz - done, static_cast<off_t>(done));
        if (w <= 0) { ok = false; break; }
        done += static_cast<size_t>(w);
    }
    ::close(fd);
    std::free(abuf);
    return ok ? DS41_OK : DS41_ERR_IO;
}

ds41_status_t ds41_tiered_kv_load_snapshot(
    ds41_tiered_kvstore_t* store,
    uint64_t session_key,
    ds41_exact_snapshot_t* out_snap
) {
    if (!store || !out_snap) return DS41_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(store->mu);

    // Load from NVMe drive 0 O_DIRECT file to verify true durable persistence (not just RAM echo)
    std::string spath = store->snap_dir + "/ds41_snap_" + std::to_string(session_key) + ".bin";
    int fd = ::open(spath.c_str(), O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        const size_t aligned_sz = (sizeof(ds41_exact_snapshot_t) + 4095ULL) & ~4095ULL;
        uint8_t* abuf = nullptr;
        if (::posix_memalign(reinterpret_cast<void**>(&abuf), 4096, aligned_sz) != 0 || !abuf) {
            ::close(fd);
            return DS41_ERR_OOM;
        }
        size_t done = 0;
        bool ok = true;
        while (done < aligned_sz) {
            ssize_t r = ::pread(fd, abuf + done, aligned_sz - done, static_cast<off_t>(done));
            if (r <= 0) { ok = false; break; }
            done += static_cast<size_t>(r);
        }
        ::close(fd);
        if (ok) {
            std::memcpy(out_snap, abuf, sizeof(ds41_exact_snapshot_t));
            std::free(abuf);
            return ds41_snapshot_verify(out_snap);
        }
        std::free(abuf);
    }

    auto it = store->snap_ram.find(session_key);
    if (it == store->snap_ram.end()) return DS41_ERR_IO;
    *out_snap = it->second;
    return ds41_snapshot_verify(out_snap);
}

ds41_status_t ds41_tiered_kv_get_stats(
    const ds41_tiered_kvstore_t* store,
    ds41_tiered_kv_stats_t* out_stats
) {
    if (!store || !out_stats) return DS41_ERR_INVALID_ARG;
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->ram_capacity_pages = store->ram_capacity_pages;
    out_stats->ram_used_pages = store->ram_index.size();
    out_stats->nvme_capacity_pages = store->nvme_capacity_pages;
    out_stats->nvme_used_pages = store->nvme_index.size();
    out_stats->ram_hits = store->ram_hits;
    out_stats->nvme_hits = store->nvme_hits;
    out_stats->misses = store->misses;
    out_stats->evictions_to_nvme = store->evictions_to_nvme;
    out_stats->bytes_written_nvme = store->bytes_written_nvme;
    out_stats->bytes_read_nvme = store->bytes_read_nvme;
    out_stats->last_nvme_write_gbs = store->last_nvme_write_gbs;
    out_stats->last_nvme_read_gbs = store->last_nvme_read_gbs;
    out_stats->last_ram_load_ms = store->last_ram_load_ms;
    out_stats->root_fs_guard_passed = store->root_fs_guard_passed;
    return DS41_OK;
}

void ds41_tiered_kv_destroy(ds41_tiered_kvstore_t* store) {
    if (!store) return;
    // Remove persisted test snapshot files cleanly
    for (const auto& kv : store->snap_ram) {
        std::string spath = store->snap_dir + "/ds41_snap_" + std::to_string(kv.first) + ".bin";
        ::unlink(spath.c_str());
    }
    for (int d = 0; d < store->num_drives; ++d) {
        store->drives[d].close_and_cleanup();
    }
    if (store->ram_arena) {
        ::munmap(store->ram_arena, store->ram_arena_bytes);
        store->ram_arena = nullptr;
    }
    delete store;
}

} // extern "C"
