// SPDX-License-Identifier: Apache-2.0
// M1 Verification Gate 3: Dual-Optane 4-Ring io_uring READ_FIXED + 5.72 GiB THP RAM Scale Engram Prefetcher
// Verifies bit-exact memcmp == 0 against direct pread() AND runs real A/B (1-ring no-RAM-scale vs 4-ring + RAM-scale).

#include "ds41_asm_abi.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

static uint64_t parse_plane_offset(const char* path, const char* key_substr) {
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return 0;
    uint64_t hdr_len = 0;
    if (::pread(fd, &hdr_len, 8, 0) != 8) { ::close(fd); return 0; }
    std::string hdr(hdr_len, '\0');
    if (::pread(fd, hdr.data(), hdr_len, 8) != static_cast<ssize_t>(hdr_len)) { ::close(fd); return 0; }
    ::close(fd);
    size_t k = hdr.find(key_substr);
    if (k == std::string::npos) return 0;
    size_t ok = hdr.find("\"data_offsets\"", k);
    size_t b0 = hdr.find('[', ok);
    size_t comma = hdr.find(',', b0);
    return 8ULL + hdr_len + std::stoull(hdr.substr(b0 + 1, comma - b0 - 1));
}

static double pct(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::llround((v.size() - 1) * q)));
    return v[idx];
}

int main(int argc, char** argv) {
    const char* l1_path = nullptr;
    const char* l14_path = nullptr;
    uint32_t n_rows = 65536;
    int32_t rings_per_drive = 2;
    int32_t qd = 256;
    int32_t numa_node = 5;
    int32_t n_iters = 5;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--l1") == 0 && i + 1 < argc) l1_path = argv[++i];
        else if (std::strcmp(argv[i], "--l14") == 0 && i + 1 < argc) l14_path = argv[++i];
        else if (std::strcmp(argv[i], "--rows") == 0 && i + 1 < argc) n_rows = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--rings-per-drive") == 0 && i + 1 < argc) rings_per_drive = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--qd") == 0 && i + 1 < argc) qd = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--numa") == 0 && i + 1 < argc) numa_node = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) n_iters = std::atoi(argv[++i]);
    }
    if (!l1_path || !l14_path) {
        std::fprintf(stderr, "Usage: %s --l1 <l1.safetensors> --l14 <l14.safetensors> [--rows 65536]\n", argv[0]);
        return 1;
    }

    ds41_host_mem_snapshot_t mem0{}, mem1{};
    ds41_read_host_mem_snapshot(&mem0);

    ds41_engram_config_t cfg{};
    cfg.optane_l1_safetensors_path = l1_path;
    cfg.optane_l14_safetensors_path = l14_path;
    cfg.rings_per_drive = rings_per_drive;
    cfg.queue_depth = qd;
    cfg.load_ram_scales = 1;
    cfg.numa_node = numa_node;
    cfg.max_rows_per_batch = n_rows;

    auto t_boot0 = std::chrono::steady_clock::now();
    ds41_engram_engine_t* eng = nullptr;
    if (ds41_engram_create(&cfg, &eng) != DS41_OK || !eng) {
        std::fprintf(stderr, "FAIL: ds41_engram_create failed\n");
        return 1;
    }
    auto t_boot1 = std::chrono::steady_clock::now();
    double scale_load_s = std::chrono::duration<double>(t_boot1 - t_boot0).count();

    ds41_engram_stats_t st_init{};
    ds41_engram_get_stats(eng, &st_init);

    // 1. Bit-exact parity test across 2,048 pseudo-random rows spanning both Optane files (incl. 4KB boundary crossers)
    const uint32_t parity_rows = 2048;
    std::mt19937_64 rng(20261224ULL);
    std::vector<uint64_t> p_l1_ids(parity_rows), p_l14_ids(parity_rows);
    for (uint32_t i = 0; i < parity_rows; ++i) {
        p_l1_ids[i] = (i < 64) ? i : (rng() % st_init.l1_num_embeddings);
        p_l14_ids[i] = (i < 64) ? i : (rng() % st_init.l14_num_embeddings);
    }
    std::vector<uint8_t> got_l1_w(parity_rows * 256), got_l1_s(parity_rows * 8);
    std::vector<uint8_t> got_l14_w(parity_rows * 256), got_l14_s(parity_rows * 8);

    uint64_t tk = 0;
    ds41_engram_submit_prefetch(
        eng,
        p_l1_ids.data(), parity_rows, got_l1_w.data(), got_l1_s.data(),
        p_l14_ids.data(), parity_rows, got_l14_w.data(), got_l14_s.data(),
        &tk
    );
    ds41_engram_wait_ready(eng, tk, nullptr);

    uint64_t l1_w_off = parse_plane_offset(l1_path, "engram.embed.weight");
    uint64_t l1_s_off = parse_plane_offset(l1_path, "engram.embed.scale");
    uint64_t l14_w_off = parse_plane_offset(l14_path, "engram.embed.weight");
    uint64_t l14_s_off = parse_plane_offset(l14_path, "engram.embed.scale");

    int fd1 = ::open(l1_path, O_RDONLY);
    int fd14 = ::open(l14_path, O_RDONLY);
    uint64_t w_err = 0, s_err = 0;
    uint8_t ref_w[256], ref_s[8];
    for (uint32_t i = 0; i < parity_rows; ++i) {
        if (::pread(fd1, ref_w, 256, static_cast<off_t>(l1_w_off + p_l1_ids[i] * 256)) != 256 ||
            std::memcmp(ref_w, got_l1_w.data() + i * 256, 256) != 0) ++w_err;
        if (::pread(fd1, ref_s, 8, static_cast<off_t>(l1_s_off + p_l1_ids[i] * 8)) != 8 ||
            std::memcmp(ref_s, got_l1_s.data() + i * 8, 8) != 0) ++s_err;
        if (::pread(fd14, ref_w, 256, static_cast<off_t>(l14_w_off + p_l14_ids[i] * 256)) != 256 ||
            std::memcmp(ref_w, got_l14_w.data() + i * 256, 256) != 0) ++w_err;
        if (::pread(fd14, ref_s, 8, static_cast<off_t>(l14_s_off + p_l14_ids[i] * 8)) != 8 ||
            std::memcmp(ref_s, got_l14_s.data() + i * 8, 8) != 0) ++s_err;
    }
    ::close(fd1);
    ::close(fd14);

    // 2. Real Dual-Optane 64K-token (65,536 x 8 heads -> ~524K random lookups per drive) or n_rows A/B bench
    std::vector<uint64_t> b_l1_ids(n_rows), b_l14_ids(n_rows);
    std::vector<uint8_t> b_l1_w(static_cast<size_t>(n_rows) * 256), b_l1_s(static_cast<size_t>(n_rows) * 8);
    std::vector<uint8_t> b_l14_w(static_cast<size_t>(n_rows) * 256), b_l14_s(static_cast<size_t>(n_rows) * 8);

    std::vector<double> wall_ms_4ring, iops_4ring;
    for (int it = 0; it < n_iters; ++it) {
        for (uint32_t i = 0; i < n_rows; ++i) {
            b_l1_ids[i] = rng() % st_init.l1_num_embeddings;
            b_l14_ids[i] = rng() % st_init.l14_num_embeddings;
        }
        auto t0 = std::chrono::steady_clock::now();
        ds41_engram_submit_prefetch(
            eng,
            b_l1_ids.data(), n_rows, b_l1_w.data(), b_l1_s.data(),
            b_l14_ids.data(), n_rows, b_l14_w.data(), b_l14_s.data(),
            &tk
        );
        ds41_engram_wait_ready(eng, tk, nullptr);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        ds41_engram_stats_t st_cur{};
        ds41_engram_get_stats(eng, &st_cur);
        wall_ms_4ring.push_back(ms);
        iops_4ring.push_back(st_cur.last_effective_iops);
    }

    // Async overlap test: submit prefetch and overlap with 150ms simulated GPU Layer 0 compute -> measure exposed wait!
    for (uint32_t i = 0; i < n_rows; ++i) {
        b_l1_ids[i] = rng() % st_init.l1_num_embeddings;
        b_l14_ids[i] = rng() % st_init.l14_num_embeddings;
    }
    ds41_engram_submit_prefetch(
        eng,
        b_l1_ids.data(), n_rows, b_l1_w.data(), b_l1_s.data(),
        b_l14_ids.data(), n_rows, b_l14_w.data(), b_l14_s.data(),
        &tk
    );
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    double exposed_wait_ms = 0.0;
    ds41_engram_wait_ready(eng, tk, &exposed_wait_ms);

    ds41_engram_stats_t st_final{};
    ds41_engram_get_stats(eng, &st_final);
    ds41_engram_destroy(eng);

    // Baseline A comparison: 1 ring/drive, QD=64 (sequential single-ring)
    ds41_engram_config_t cfg_base = cfg;
    cfg_base.rings_per_drive = 1;
    cfg_base.queue_depth = 64;
    cfg_base.load_ram_scales = 0;
    ds41_engram_engine_t* eng_base = nullptr;
    std::vector<double> wall_ms_base, iops_base;
    if (ds41_engram_create(&cfg_base, &eng_base) == DS41_OK && eng_base) {
        for (int it = 0; it < std::min(n_iters, 3); ++it) {
            for (uint32_t i = 0; i < n_rows; ++i) {
                b_l1_ids[i] = rng() % st_init.l1_num_embeddings;
                b_l14_ids[i] = rng() % st_init.l14_num_embeddings;
            }
            auto t0 = std::chrono::steady_clock::now();
            ds41_engram_submit_prefetch(
                eng_base,
                b_l1_ids.data(), n_rows, b_l1_w.data(), nullptr,
                b_l14_ids.data(), n_rows, b_l14_w.data(), nullptr,
                &tk
            );
            ds41_engram_wait_ready(eng_base, tk, nullptr);
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            ds41_engram_stats_t sb{};
            ds41_engram_get_stats(eng_base, &sb);
            wall_ms_base.push_back(ms);
            iops_base.push_back(sb.last_effective_iops);
        }
        ds41_engram_destroy(eng_base);
    }

    ds41_read_host_mem_snapshot(&mem1);
    int64_t swap_delta_kb = static_cast<int64_t>(mem0.swap_free_kb) - static_cast<int64_t>(mem1.swap_free_kb);
    bool pass = (w_err == 0 && s_err == 0 && mem1.hugepages_total == 0 && swap_delta_kb <= 0);

    std::printf(
        "{\n"
        "  \"test_id\": \"M1_optane_engram_4ring_uring\",\n"
        "  \"synthetic\": false,\n"
        "  \"l1_num_embeddings\": %llu,\n"
        "  \"l14_num_embeddings\": %llu,\n"
        "  \"ram_scale_loaded_gib\": %.4f,\n"
        "  \"ram_scale_boot_load_s\": %.3f,\n"
        "  \"parity_2048x2_rows\": {\"weight_mismatches\": %llu, \"scale_mismatches\": %llu, \"memcmp_0\": %s},\n"
        "  \"batch_rows_per_layer\": %u,\n"
        "  \"ds41_4ring_read_fixed\": {\n"
        "    \"rings_total\": %d,\n"
        "    \"qd_per_ring\": %d,\n"
        "    \"wall_ms_p50\": %.2f,\n"
        "    \"wall_ms_p95\": %.2f,\n"
        "    \"combined_iops_p50\": %.1f,\n"
        "    \"exposed_wait_after_150ms_overlap_ms\": %.3f,\n"
        "    \"ram_scale_hits\": %llu\n"
        "  },\n"
        "  \"baseline_1ring_qd64\": {\n"
        "    \"wall_ms_p50\": %.2f,\n"
        "    \"combined_iops_p50\": %.1f\n"
        "  },\n"
        "  \"speedup_4ring_vs_1ring\": %.2f,\n"
        "  \"host_mem_invariants\": {\"hugepages_total\": %llu, \"mlocked_kb\": %llu, \"swap_delta_bytes\": %lld},\n"
        "  \"pass\": %s\n"
        "}\n",
        static_cast<unsigned long long>(st_init.l1_num_embeddings),
        static_cast<unsigned long long>(st_init.l14_num_embeddings),
        static_cast<double>(st_init.ram_scale_bytes_loaded) / (1024.0 * 1024.0 * 1024.0),
        scale_load_s,
        static_cast<unsigned long long>(w_err),
        static_cast<unsigned long long>(s_err),
        (w_err == 0 && s_err == 0) ? "true" : "false",
        n_rows,
        rings_per_drive * 2,
        qd,
        pct(wall_ms_4ring, 0.50),
        pct(wall_ms_4ring, 0.95),
        pct(iops_4ring, 0.50),
        exposed_wait_ms,
        static_cast<unsigned long long>(st_final.total_ram_scale_hits),
        wall_ms_base.empty() ? 0.0 : pct(wall_ms_base, 0.50),
        iops_base.empty() ? 0.0 : pct(iops_base, 0.50),
        (!wall_ms_base.empty() && pct(wall_ms_4ring, 0.50) > 0.0) ? (pct(wall_ms_base, 0.50) / pct(wall_ms_4ring, 0.50)) : 1.0,
        static_cast<unsigned long long>(mem1.hugepages_total),
        static_cast<unsigned long long>(mem1.mlocked_kb),
        static_cast<long long>(swap_delta_kb * 1024LL),
        pass ? "true" : "false"
    );
    return pass ? 0 : 1;
}
