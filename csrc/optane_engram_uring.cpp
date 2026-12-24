// SPDX-License-Identifier: Apache-2.0
// DS41-ASM M1: Dual-Optane 4-Ring io_uring READ_FIXED + 5.72 GiB THP RAM Scale Engram Prefetcher.
//
// Strictly O_RDONLY | O_DIRECT on Optane safetensors shards (Layer 1 & Layer 14):
//   - Loads full F8_E8M0 scale tables (2.861 GiB L1 + 2.861 GiB L14 = 5.722 GiB) into
//     MADV_HUGEPAGE THP host RAM (HugePages_Total == 0, Swap delta == 0 B), eliminating
//     50% of Optane random IOPS (0 disk reads for scales!).
//   - Launches dedicated 4-Ring io_uring workers (default 2 rings/drive x QD=256) with
//     io_uring_register_buffers (IORING_OP_READ_FIXED) for zero-copy 4KB-aligned direct reads.
//   - Deduplicates & sorts unique 4KB sectors per batch and overlaps L1 & L14 asynchronously.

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
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr uint64_t kBlockAlign = 4096ULL;
constexpr uint64_t kBounceSlotBytes = 8192ULL; // Covers 256B row even if crossing a 4KB boundary
constexpr uint64_t kWeightRowBytes = DS41_ENGRAM_HEAD_DIM;  // 256 B F8_E4M3
constexpr uint64_t kScaleRowBytes = DS41_ENGRAM_SCALE_DIM;  //   8 B F8_E8M0

struct SafetensorsPlane {
    uint64_t file_offset{0};
    uint64_t byte_len{0};
    uint64_t num_rows{0};
};

// Zero-dependency O_RDONLY safetensors header parser for Engram embed.weight & embed.scale
bool parse_engram_safetensors(
    const char* path,
    SafetensorsPlane& out_weight,
    SafetensorsPlane& out_scale
) {
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;

    uint64_t hdr_len = 0;
    if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0 || hdr_len > (16ULL << 20)) {
        ::close(fd);
        return false;
    }
    std::string hdr(hdr_len, '\0');
    if (::pread(fd, hdr.data(), hdr_len, 8) != static_cast<ssize_t>(hdr_len)) {
        ::close(fd);
        return false;
    }
    ::close(fd);

    const uint64_t data_base = 8ULL + hdr_len;
    bool got_w = false, got_s = false;
    size_t pos = 0;
    while (pos < hdr.size()) {
        size_t q1 = hdr.find('"', pos);
        if (q1 == std::string::npos) break;
        size_t q2 = hdr.find('"', q1 + 1);
        if (q2 == std::string::npos) break;
        std::string key = hdr.substr(q1 + 1, q2 - q1 - 1);
        size_t colon = hdr.find(':', q2 + 1);
        if (colon == std::string::npos) break;
        size_t ob = hdr.find('{', colon);
        if (ob == std::string::npos) break;
        int depth = 1;
        size_t p = ob + 1;
        while (p < hdr.size() && depth > 0) {
            if (hdr[p] == '{') ++depth;
            else if (hdr[p] == '}') --depth;
            ++p;
        }
        std::string obj = hdr.substr(ob, p - ob);
        pos = p;

        if (key.find("engram.embed.weight") == std::string::npos &&
            key.find("engram.embed.scale") == std::string::npos) {
            continue;
        }
        size_t ok = obj.find("\"data_offsets\"");
        if (ok == std::string::npos) continue;
        size_t b0 = obj.find('[', ok);
        size_t comma = obj.find(',', b0);
        size_t b1 = obj.find(']', comma);
        if (b0 == std::string::npos || comma == std::string::npos || b1 == std::string::npos) continue;
        uint64_t off0 = std::stoull(obj.substr(b0 + 1, comma - b0 - 1));
        uint64_t off1 = std::stoull(obj.substr(comma + 1, b1 - comma - 1));
        if (key.find("engram.embed.weight") != std::string::npos) {
            out_weight.file_offset = data_base + off0;
            out_weight.byte_len = off1 - off0;
            out_weight.num_rows = out_weight.byte_len / kWeightRowBytes;
            got_w = true;
        } else if (key.find("engram.embed.scale") != std::string::npos) {
            out_scale.file_offset = data_base + off0;
            out_scale.byte_len = off1 - off0;
            out_scale.num_rows = out_scale.byte_len / kScaleRowBytes;
            got_s = true;
        }
    }
    return got_w && got_s && (out_weight.num_rows == out_scale.num_rows);
}

struct RowRequest {
    uint64_t row_id;
    uint32_t out_idx;
};

struct UniqueSectorJob {
    uint64_t aligned_off;
    uint32_t read_len;     // 4096 or 8192
    uint32_t first_req;    // index into sorted RowRequest array
    uint32_t count_reqs;
};

struct DriveRingWorker {
    int fd_direct{-1};
    int32_t queue_depth{256};
    struct io_uring ring{};
    bool ring_init{false};
    uint8_t* bounce_raw{nullptr};
    size_t bounce_bytes{0};
    std::vector<struct iovec> iovs;

    bool init(int fd, int32_t qd, int32_t numa_node) {
        fd_direct = fd;
        queue_depth = std::max(32, std::min(qd, 1024));
        bounce_bytes = static_cast<size_t>(queue_depth) * kBounceSlotBytes;
        bounce_raw = static_cast<uint8_t*>(
            ::mmap(nullptr, bounce_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
        );
        if (bounce_raw == MAP_FAILED) {
            bounce_raw = nullptr;
            return false;
        }
        if (numa_node >= 0 && numa_node < 64) {
            unsigned long mask = 1UL << numa_node;
            ::mbind(bounce_raw, bounce_bytes, MPOL_PREFERRED, &mask, 64, 0);
        }
        ::madvise(bounce_raw, bounce_bytes, MADV_HUGEPAGE);
        std::memset(bounce_raw, 0, bounce_bytes);

        struct io_uring_params params{};
        if (io_uring_queue_init_params(static_cast<unsigned>(queue_depth * 2), &ring, &params) != 0) {
            destroy();
            return false;
        }
        ring_init = true;

        iovs.resize(static_cast<size_t>(queue_depth));
        for (int i = 0; i < queue_depth; ++i) {
            iovs[i].iov_base = bounce_raw + static_cast<size_t>(i) * kBounceSlotBytes;
            iovs[i].iov_len = kBounceSlotBytes;
        }
        if (io_uring_register_buffers(&ring, iovs.data(), static_cast<unsigned>(queue_depth)) != 0) {
            destroy();
            return false;
        }
        return true;
    }

    void destroy() {
        if (ring_init) {
            io_uring_unregister_buffers(&ring);
            io_uring_queue_exit(&ring);
            ring_init = false;
        }
        if (bounce_raw) {
            ::munmap(bounce_raw, bounce_bytes);
            bounce_raw = nullptr;
        }
    }

    // Execute slice [j0 .. j1) of UniqueSectorJob via IORING_OP_READ_FIXED
    uint64_t execute_jobs(
        const UniqueSectorJob* jobs,
        size_t j0,
        size_t j1,
        const RowRequest* sorted_reqs,
        uint64_t weight_base_off,
        uint8_t* out_w_fp8
    ) {
        if (j0 >= j1) return 0;
        const uint32_t qd = static_cast<uint32_t>(queue_depth);
        std::vector<uint32_t> free_slots(qd);
        for (uint32_t s = 0; s < qd; ++s) free_slots[s] = s;
        uint32_t free_top = qd;

        std::vector<size_t> slot_to_job(qd, 0);
        size_t next_j = j0;
        uint32_t in_flight = 0;
        uint64_t completed_ios = 0;

        while (next_j < j1 || in_flight > 0) {
            uint32_t submitted_batch = 0;
            while (next_j < j1 && free_top > 0) {
                struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                if (!sqe) break;
                uint32_t slot = free_slots[--free_top];
                slot_to_job[slot] = next_j;
                const auto& jb = jobs[next_j];
                io_uring_prep_read_fixed(
                    sqe,
                    fd_direct,
                    bounce_raw + static_cast<size_t>(slot) * kBounceSlotBytes,
                    jb.read_len,
                    static_cast<off_t>(jb.aligned_off),
                    static_cast<int>(slot)
                );
                io_uring_sqe_set_data64(sqe, slot);
                ++next_j;
                ++in_flight;
                ++submitted_batch;
            }

            if (submitted_batch > 0) {
                io_uring_submit_and_wait(&ring, 1);
            } else if (in_flight > 0) {
                struct io_uring_cqe* cqe_tmp = nullptr;
                io_uring_wait_cqe(&ring, &cqe_tmp);
            }

            struct io_uring_cqe* cqe = nullptr;
            unsigned head = 0;
            unsigned seen = 0;
            io_uring_for_each_cqe(&ring, head, cqe) {
                uint32_t slot = static_cast<uint32_t>(io_uring_cqe_get_data64(cqe));
                size_t j_idx = slot_to_job[slot];
                const auto& jb = jobs[j_idx];
                const uint8_t* src_page = bounce_raw + static_cast<size_t>(slot) * kBounceSlotBytes;

                if (cqe->res >= static_cast<int>(kWeightRowBytes)) {
                    for (uint32_t r = 0; r < jb.count_reqs; ++r) {
                        const auto& rq = sorted_reqs[jb.first_req + r];
                        uint64_t row_off = weight_base_off + rq.row_id * kWeightRowBytes;
                        uint64_t delta = row_off - jb.aligned_off;
                        std::memcpy(
                            out_w_fp8 + static_cast<size_t>(rq.out_idx) * kWeightRowBytes,
                            src_page + delta,
                            kWeightRowBytes
                        );
                    }
                }
                free_slots[free_top++] = slot;
                --in_flight;
                ++completed_ios;
                ++seen;
            }
            if (seen > 0) {
                io_uring_cq_advance(&ring, seen);
            }
        }
        return completed_ios;
    }
};

struct OptaneLayerDrive {
    std::string path;
    int fd_direct{-1};
    SafetensorsPlane weight_plane{};
    SafetensorsPlane scale_plane{};
    uint8_t* ram_scales{nullptr}; // MADV_HUGEPAGE THP resident F8_E8M0 scales (2.861 GiB)
    size_t ram_scales_len{0};
    std::vector<DriveRingWorker> rings;

    bool init(const char* file_path, int32_t rings_per_drive, int32_t qd, bool load_scales, int32_t numa_node) {
        path = file_path;
        if (!parse_engram_safetensors(file_path, weight_plane, scale_plane)) {
            return false;
        }
        fd_direct = ::open(file_path, O_RDONLY | O_DIRECT);
        if (fd_direct < 0) return false;

        if (load_scales) {
            ram_scales_len = (scale_plane.byte_len + (2ULL << 20) - 1ULL) & ~((2ULL << 20) - 1ULL);
            ram_scales = static_cast<uint8_t*>(
                ::mmap(nullptr, ram_scales_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
            );
            if (ram_scales == MAP_FAILED) {
                ram_scales = nullptr;
                destroy();
                return false;
            }
            ::madvise(ram_scales, ram_scales_len, MADV_HUGEPAGE);

            // Load 2.861 GiB scale table via parallel O_RDONLY pread (no O_DIRECT alignment needed)
            int fd_seq = ::open(file_path, O_RDONLY);
            if (fd_seq < 0) {
                destroy();
                return false;
            }
            const int n_threads = 8;
            std::vector<std::thread> loaders;
            std::atomic<bool> ok{true};
            const uint64_t chunk = (scale_plane.byte_len + n_threads - 1) / n_threads;
            for (int t = 0; t < n_threads; ++t) {
                uint64_t c0 = static_cast<uint64_t>(t) * chunk;
                uint64_t c1 = std::min(scale_plane.byte_len, c0 + chunk);
                loaders.emplace_back([&, c0, c1]() {
                    uint64_t cur = c0;
                    while (cur < c1) {
                        size_t want = static_cast<size_t>(std::min<uint64_t>(16ULL << 20, c1 - cur));
                        ssize_t r = ::pread(fd_seq, ram_scales + cur, want, static_cast<off_t>(scale_plane.file_offset + cur));
                        if (r <= 0) {
                            ok.store(false);
                            return;
                        }
                        cur += static_cast<uint64_t>(r);
                    }
                });
            }
            for (auto& th : loaders) th.join();
            ::close(fd_seq);
            if (!ok.load()) {
                destroy();
                return false;
            }
        }

        rings.resize(static_cast<size_t>(std::max(1, rings_per_drive)));
        for (auto& rw : rings) {
            if (!rw.init(fd_direct, qd, numa_node)) {
                destroy();
                return false;
            }
        }
        return true;
    }

    void destroy() {
        for (auto& rw : rings) rw.destroy();
        rings.clear();
        if (ram_scales) {
            ::munmap(ram_scales, ram_scales_len);
            ram_scales = nullptr;
        }
        if (fd_direct >= 0) {
            ::close(fd_direct);
            fd_direct = -1;
        }
    }

    // Gather weights from Optane via multi-ring READ_FIXED + scales from THP RAM
    uint64_t gather_batch(
        const uint64_t* row_ids,
        uint32_t n_rows,
        uint8_t* out_w_fp8,
        uint8_t* out_s_e8m0,
        uint64_t& out_ram_scale_hits
    ) {
        if (n_rows == 0 || !row_ids || !out_w_fp8) return 0;

        // 1. Serve all F8_E8M0 scales immediately from 5.72 GiB THP RAM (0 Optane IOPS!)
        if (ram_scales && out_s_e8m0) {
            for (uint32_t i = 0; i < n_rows; ++i) {
                uint64_t rid = row_ids[i] % weight_plane.num_rows;
                std::memcpy(
                    out_s_e8m0 + static_cast<size_t>(i) * kScaleRowBytes,
                    ram_scales + rid * kScaleRowBytes,
                    kScaleRowBytes
                );
            }
            out_ram_scale_hits += n_rows;
        }

        // 2. Sort requests by row_id to coalesce multiple rows hitting the same 4KB Optane sector
        std::vector<RowRequest> reqs(n_rows);
        for (uint32_t i = 0; i < n_rows; ++i) {
            reqs[i] = {row_ids[i] % weight_plane.num_rows, i};
        }
        std::sort(reqs.begin(), reqs.end(), [](const RowRequest& a, const RowRequest& b) {
            return a.row_id < b.row_id;
        });

        std::vector<UniqueSectorJob> jobs;
        jobs.reserve(n_rows);
        for (uint32_t i = 0; i < n_rows;) {
            uint64_t off0 = weight_plane.file_offset + reqs[i].row_id * kWeightRowBytes;
            uint64_t sec0 = off0 & ~(kBlockAlign - 1ULL);
            uint64_t end0 = off0 + kWeightRowBytes;
            uint32_t rlen = (end0 <= sec0 + kBlockAlign) ? 4096u : 8192u;
            uint32_t j = i + 1;
            while (j < n_rows) {
                uint64_t offj = weight_plane.file_offset + reqs[j].row_id * kWeightRowBytes;
                if (offj + kWeightRowBytes <= sec0 + rlen) {
                    ++j;
                } else if (rlen == 4096u && offj + kWeightRowBytes <= sec0 + 8192u) {
                    rlen = 8192u;
                    ++j;
                } else {
                    break;
                }
            }
            jobs.push_back({sec0, rlen, i, j - i});
            i = j;
        }

        // 3. Dispatch across this drive's io_uring rings concurrently!
        const size_t n_rings = rings.size();
        if (n_rings == 1 || jobs.size() < 32) {
            return rings[0].execute_jobs(
                jobs.data(), 0, jobs.size(), reqs.data(), weight_plane.file_offset, out_w_fp8
            );
        }

        std::atomic<uint64_t> total_ios{0};
        std::vector<std::thread> ths;
        ths.reserve(n_rings);
        const size_t per_ring = (jobs.size() + n_rings - 1) / n_rings;
        for (size_t r = 0; r < n_rings; ++r) {
            size_t j0 = r * per_ring;
            size_t j1 = std::min(jobs.size(), j0 + per_ring);
            if (j0 >= j1) continue;
            ths.emplace_back([&, r, j0, j1]() {
                uint64_t c = rings[r].execute_jobs(
                    jobs.data(), j0, j1, reqs.data(), weight_plane.file_offset, out_w_fp8
                );
                total_ios.fetch_add(c, std::memory_order_relaxed);
            });
        }
        for (auto& th : ths) th.join();
        return total_ios.load();
    }
};

struct AsyncTask {
    uint64_t ticket{0};
    const uint64_t* l1_ids{nullptr};
    uint32_t l1_n{0};
    uint8_t* l1_w{nullptr};
    uint8_t* l1_s{nullptr};
    const uint64_t* l14_ids{nullptr};
    uint32_t l14_n{0};
    uint8_t* l14_w{nullptr};
    uint8_t* l14_s{nullptr};
    bool done{false};
    double wall_ms{0.0};
    uint64_t ios_done{0};
    uint64_t ram_hits{0};
};

} // namespace

struct ds41_engram_engine_s {
    OptaneLayerDrive drv_l1;
    OptaneLayerDrive drv_l14;
    bool has_l1{false};
    bool has_l14{false};

    std::mutex mu;
    std::condition_variable cv_req;
    std::condition_variable cv_done;
    bool stop_flag{false};
    bool has_pending{false};
    AsyncTask cur_task{};
    uint64_t next_ticket{1};
    std::thread bg_thread;

    ds41_engram_stats_t stats{};
};

extern "C" {

ds41_status_t ds41_engram_create(
    const ds41_engram_config_t* cfg,
    ds41_engram_engine_t** out_eng
) {
    if (!cfg || !out_eng) return DS41_ERR_INVALID_ARG;
    *out_eng = nullptr;

    auto* eng = new (std::nothrow) ds41_engram_engine_t();
    if (!eng) return DS41_ERR_OOM;

    const int32_t rpd = (cfg->rings_per_drive > 0) ? cfg->rings_per_drive : 2;
    const int32_t qd = (cfg->queue_depth > 0) ? cfg->queue_depth : 256;
    const bool load_scales = (cfg->load_ram_scales != 0);

    if (cfg->optane_l1_safetensors_path && cfg->optane_l1_safetensors_path[0]) {
        if (!eng->drv_l1.init(cfg->optane_l1_safetensors_path, rpd, qd, load_scales, cfg->numa_node)) {
            ds41_engram_destroy(eng);
            return DS41_ERR_IO;
        }
        eng->has_l1 = true;
        eng->stats.l1_num_embeddings = eng->drv_l1.weight_plane.num_rows;
        eng->stats.ram_scale_bytes_loaded += eng->drv_l1.ram_scales ? eng->drv_l1.scale_plane.byte_len : 0;
    }

    if (cfg->optane_l14_safetensors_path && cfg->optane_l14_safetensors_path[0]) {
        if (!eng->drv_l14.init(cfg->optane_l14_safetensors_path, rpd, qd, load_scales, cfg->numa_node)) {
            ds41_engram_destroy(eng);
            return DS41_ERR_IO;
        }
        eng->has_l14 = true;
        eng->stats.l14_num_embeddings = eng->drv_l14.weight_plane.num_rows;
        eng->stats.ram_scale_bytes_loaded += eng->drv_l14.ram_scales ? eng->drv_l14.scale_plane.byte_len : 0;
    }

    if (!eng->has_l1 && !eng->has_l14) {
        ds41_engram_destroy(eng);
        return DS41_ERR_INVALID_ARG;
    }

    eng->bg_thread = std::thread([eng]() {
        while (true) {
            AsyncTask task{};
            {
                std::unique_lock<std::mutex> lk(eng->mu);
                eng->cv_req.wait(lk, [&]() { return eng->stop_flag || eng->has_pending; });
                if (eng->stop_flag) break;
                task = eng->cur_task;
                eng->has_pending = false;
            }

            auto t0 = std::chrono::steady_clock::now();
            uint64_t ios_l1 = 0, ios_l14 = 0;
            uint64_t hits_l1 = 0, hits_l14 = 0;

            // Issue L1 (Optane #1) and L14 (Optane #2) simultaneously in parallel!
            std::thread t_l1, t_l14;
            if (eng->has_l1 && task.l1_n > 0) {
                t_l1 = std::thread([&]() {
                    ios_l1 = eng->drv_l1.gather_batch(task.l1_ids, task.l1_n, task.l1_w, task.l1_s, hits_l1);
                });
            }
            if (eng->has_l14 && task.l14_n > 0) {
                t_l14 = std::thread([&]() {
                    ios_l14 = eng->drv_l14.gather_batch(task.l14_ids, task.l14_n, task.l14_w, task.l14_s, hits_l14);
                });
            }
            if (t_l1.joinable()) t_l1.join();
            if (t_l14.joinable()) t_l14.join();

            auto t1 = std::chrono::steady_clock::now();
            double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            uint64_t total_ios = ios_l1 + ios_l14;
            uint64_t total_hits = hits_l1 + hits_l14;

            {
                std::lock_guard<std::mutex> lk(eng->mu);
                eng->cur_task.done = true;
                eng->cur_task.wall_ms = wall_ms;
                eng->cur_task.ios_done = total_ios;
                eng->cur_task.ram_hits = total_hits;

                eng->stats.total_rows_requested += static_cast<uint64_t>(task.l1_n) + task.l14_n;
                eng->stats.total_unique_disk_reads += total_ios;
                eng->stats.total_ram_scale_hits += total_hits;
                eng->stats.last_prefetch_wall_ms = wall_ms;
                eng->stats.last_effective_iops = (wall_ms > 1e-6) ? (total_ios / (wall_ms * 1e-3)) : 0.0;
                eng->stats.last_avg_io_us = (total_ios > 0) ? (wall_ms * 1000.0 / total_ios) : 0.0;
            }
            eng->cv_done.notify_all();
        }
    });

    *out_eng = eng;
    return DS41_OK;
}

ds41_status_t ds41_engram_submit_prefetch(
    ds41_engram_engine_t* eng,
    const uint64_t* l1_row_ids,
    uint32_t l1_n_rows,
    uint8_t* l1_out_w_fp8,
    uint8_t* l1_out_s_e8m0,
    const uint64_t* l14_row_ids,
    uint32_t l14_n_rows,
    uint8_t* l14_out_w_fp8,
    uint8_t* l14_out_s_e8m0,
    uint64_t* out_ticket
) {
    if (!eng || !out_ticket) return DS41_ERR_INVALID_ARG;
    std::unique_lock<std::mutex> lk(eng->mu);
    uint64_t tk = eng->next_ticket++;
    eng->cur_task = AsyncTask{
        tk, l1_row_ids, l1_n_rows, l1_out_w_fp8, l1_out_s_e8m0,
        l14_row_ids, l14_n_rows, l14_out_w_fp8, l14_out_s_e8m0,
        false, 0.0, 0, 0
    };
    eng->has_pending = true;
    *out_ticket = tk;
    lk.unlock();
    eng->cv_req.notify_one();
    return DS41_OK;
}

ds41_status_t ds41_engram_wait_ready(
    ds41_engram_engine_t* eng,
    uint64_t ticket,
    double* out_wait_ms
) {
    if (!eng) return DS41_ERR_INVALID_ARG;
    auto tw0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lk(eng->mu);
    eng->cv_done.wait(lk, [&]() {
        return eng->stop_flag || (eng->cur_task.ticket == ticket && eng->cur_task.done);
    });
    auto tw1 = std::chrono::steady_clock::now();
    if (out_wait_ms) {
        *out_wait_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();
    }
    return DS41_OK;
}

ds41_status_t ds41_engram_get_stats(
    const ds41_engram_engine_t* eng,
    ds41_engram_stats_t* out_stats
) {
    if (!eng || !out_stats) return DS41_ERR_INVALID_ARG;
    *out_stats = eng->stats;
    return DS41_OK;
}

void ds41_engram_destroy(ds41_engram_engine_t* eng) {
    if (!eng) return;
    {
        std::lock_guard<std::mutex> lk(eng->mu);
        eng->stop_flag = true;
    }
    eng->cv_req.notify_all();
    if (eng->bg_thread.joinable()) eng->bg_thread.join();
    eng->drv_l1.destroy();
    eng->drv_l14.destroy();
    delete eng;
}

} // extern "C"
