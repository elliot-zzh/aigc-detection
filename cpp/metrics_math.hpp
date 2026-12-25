#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace aigc_metrics {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kNegInf = -std::numeric_limits<double>::infinity();

struct StepStats {
    double log_prob = kNaN;
    int32_t rank = 1;
    double mu = kNaN;
    double var = kNaN;
};

struct CpdStepStats {
    double g = kNaN;
    double mu = kNaN;
    double var = kNaN;
};

struct Pass1Result {
    double ll = kNaN;
    double log_rank = kNaN;
    double lrr = kNaN;
    double fast_detectgpt = kNaN;
    double lastde = kNaN;
    double lastde_pp = kNaN;
};

// Compute exact log_softmax (float64 accumulation) for one logit row and
// extract observed token log-prob, 1-based exact rank, analytical mean mu,
// and analytical variance var. Optionally writes float32 log_p to out_log_p
// and/or float64 log_p to out_log_p_f64.
inline StepStats compute_step_stats(
    const float* logits,
    size_t vocab_size,
    int32_t target,
    float* out_log_p = nullptr,
    double* out_log_p_f64 = nullptr
) {
    StepStats st;
    if (vocab_size == 0 || target < 0 || static_cast<size_t>(target) >= vocab_size) {
        return st;
    }

    double max_logit = kNegInf;
    for (size_t v = 0; v < vocab_size; ++v) {
        const double z = static_cast<double>(logits[v]);
        if (std::isfinite(z) && z > max_logit) {
            max_logit = z;
        }
    }
    if (!std::isfinite(max_logit)) {
        return st;
    }

    double sum_exp = 0.0;
    const double target_z = static_cast<double>(logits[target]);
    int32_t rank = 1;
    for (size_t v = 0; v < vocab_size; ++v) {
        const double z = static_cast<double>(logits[v]);
        if (std::isfinite(z)) {
            sum_exp += std::exp(z - max_logit);
        }
        if (z > target_z) {
            ++rank;
        }
    }
    const double lse = max_logit + std::log(sum_exp);
    st.rank = rank;
    st.log_prob = target_z - lse;

    double mu = 0.0;
    for (size_t v = 0; v < vocab_size; ++v) {
        const double z = static_cast<double>(logits[v]);
        const double lp = std::isfinite(z) ? (z - lse) : kNegInf;
        if (out_log_p) {
            out_log_p[v] = static_cast<float>(lp);
        }
        if (out_log_p_f64) {
            out_log_p_f64[v] = lp;
        }
        if (std::isfinite(lp)) {
            const double p = std::exp(lp);
            if (p > 0.0) {
                mu += p * lp;
            }
        }
    }

    double var = 0.0;
    for (size_t v = 0; v < vocab_size; ++v) {
        const double z = static_cast<double>(logits[v]);
        if (!std::isfinite(z)) {
            continue;
        }
        const double lp = z - lse;
        const double p = std::exp(lp);
        if (p > 0.0) {
            const double diff = lp - mu;
            var += p * diff * diff;
        }
    }

    st.mu = mu;
    st.var = var;
    return st;
}

// Draw K surrogate token log-probs from log_p (float64, length V) at step t,
// storing sampled_l[j][t] = log_p[tilde_x_j].
// Uses a single sorted-uniforms linear scan: O(K log K + V) time, O(K) extra memory.
inline void sample_surrogate_log_probs_step(
    const double* log_p_f64,
    size_t vocab_size,
    size_t k_samples,
    size_t t,
    std::mt19937_64& rng,
    std::vector<std::vector<float>>& sampled_l,
    std::vector<std::pair<double, size_t>>& uniforms_buf
) {
    if (k_samples == 0 || vocab_size == 0) {
        return;
    }
    uniforms_buf.resize(k_samples);
    for (size_t j = 0; j < k_samples; ++j) {
        uniforms_buf[j] = {std::generate_canonical<double, 53>(rng), j};
    }
    std::sort(uniforms_buf.begin(), uniforms_buf.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    double cdf = 0.0;
    size_t idx = 0;
    size_t last_pos_v = 0;
    bool found_pos = false;
    for (size_t v = 0; v < vocab_size; ++v) {
        const double lp = log_p_f64[v];
        if (!std::isfinite(lp)) {
            continue;
        }
        const double p = std::exp(lp);
        if (p <= 0.0) {
            continue;
        }
        last_pos_v = v;
        found_pos = true;
        cdf += p;
        while (idx < k_samples && uniforms_buf[idx].first < cdf) {
            sampled_l[uniforms_buf[idx].second][t] = static_cast<float>(lp);
            ++idx;
        }
        if (idx == k_samples) {
            break;
        }
    }
    const float fallback_lp = found_pos ? static_cast<float>(log_p_f64[last_pos_v]) : 0.0f;
    while (idx < k_samples) {
        sampled_l[uniforms_buf[idx].second][t] = fallback_lp;
        ++idx;
    }
}

// Compute Lastde from a token log-prob sequence (TPS) of length n.
// Multi-scale tau in {1, 2, 3, 4}, overlapping stride 1.
// Window s = 3, adjacent cosine similarity between consecutive vectors,
// binned into eps = 10 * s = 30 uniform bins over [-1, 1].
// Agg-MDE = pop_std({DE^(tau)}) + 1e-6; Lastde = LL / Agg-MDE.
template <typename RealT>
inline double compute_lastde(const RealT* tps, size_t n) {
    constexpr int kS = 3;
    constexpr int kEps = 10 * kS; // 30
    constexpr std::array<int, 4> kScales = {1, 2, 3, 4};

    if (n == 0) {
        return kNaN;
    }

    double sum_l = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum_l += static_cast<double>(tps[i]);
    }
    const double ll = sum_l / static_cast<double>(n);

    std::vector<double> tp;
    std::vector<double> des;
    des.reserve(kScales.size());

    for (int tau : kScales) {
        if (n < static_cast<size_t>(tau + kS)) {
            continue; // need at least 2 vectors of length kS
        }
        const size_t n_cg = n - static_cast<size_t>(tau) + 1;
        const size_t n_vec = n_cg - static_cast<size_t>(kS) + 1;
        if (n_vec < 2) {
            continue;
        }

        tp.resize(n_cg);
        const double inv_tau = 1.0 / static_cast<double>(tau);
        for (size_t j = 0; j < n_cg; ++j) {
            double s_val = 0.0;
            for (int c = 0; c < tau; ++c) {
                s_val += static_cast<double>(tps[j + static_cast<size_t>(c)]);
            }
            tp[j] = s_val * inv_tau;
        }

        std::array<int64_t, kEps> counts{};
        const size_t n_pairs = n_vec - 1;
        for (size_t m = 0; m < n_pairs; ++m) {
            double dot = 0.0;
            double na = 0.0;
            double nb = 0.0;
            for (int c = 0; c < kS; ++c) {
                const double a = tp[m + static_cast<size_t>(c)];
                const double b = tp[m + 1 + static_cast<size_t>(c)];
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            double cs = 0.0;
            if (na > 1e-24 && nb > 1e-24) {
                cs = dot / (std::sqrt(na) * std::sqrt(nb));
                if (cs > 1.0) cs = 1.0;
                if (cs < -1.0) cs = -1.0;
            }
            int bin = static_cast<int>(std::floor((cs + 1.0) * 0.5 * static_cast<double>(kEps)));
            if (bin < 0) bin = 0;
            if (bin >= kEps) bin = kEps - 1;
            ++counts[static_cast<size_t>(bin)];
        }

        double de = 0.0;
        const double inv_pairs = 1.0 / static_cast<double>(n_pairs);
        for (int b = 0; b < kEps; ++b) {
            const int64_t cnt = counts[static_cast<size_t>(b)];
            if (cnt > 0) {
                const double p = static_cast<double>(cnt) * inv_pairs;
                de -= p * std::log(p);
            }
        }
        des.push_back(de);
    }

    if (des.empty()) {
        return kNaN;
    }

    double mean_de = 0.0;
    for (double d : des) {
        mean_de += d;
    }
    mean_de /= static_cast<double>(des.size());

    double var_de = 0.0;
    for (double d : des) {
        const double diff = d - mean_de;
        var_de += diff * diff;
    }
    var_de /= static_cast<double>(des.size());

    const double agg_mde = std::sqrt(var_de) + 1e-6;
    return ll / agg_mde;
}

inline double compute_lastde_pp_from_samples(
    double lastde_obs,
    const std::vector<std::vector<float>>& sampled_l
) {
    if (!std::isfinite(lastde_obs) || sampled_l.empty()) {
        return kNaN;
    }
    std::vector<double> vals;
    vals.reserve(sampled_l.size());
    for (const auto& seq : sampled_l) {
        const double v = compute_lastde(seq.data(), seq.size());
        if (std::isfinite(v)) {
            vals.push_back(v);
        }
    }
    if (vals.empty()) {
        return kNaN;
    }
    double mean_s = 0.0;
    for (double v : vals) {
        mean_s += v;
    }
    mean_s /= static_cast<double>(vals.size());

    double var_s = 0.0;
    for (double v : vals) {
        const double diff = v - mean_s;
        var_s += diff * diff;
    }
    var_s /= static_cast<double>(vals.size());

    return (lastde_obs - mean_s) / (std::sqrt(var_s) + 1e-6);
}

// Aggregate Pass-1 step arrays into final Pass-1 metrics.
inline Pass1Result aggregate_pass1(
    const std::vector<double>& l_vec,
    const std::vector<int32_t>& ranks,
    const std::vector<double>& mus,
    const std::vector<double>& vars,
    const std::vector<std::vector<float>>& sampled_l
) {
    Pass1Result res;
    const size_t t_count = l_vec.size();
    if (t_count == 0) {
        return res;
    }

    double sum_l = 0.0;
    double sum_log_r = 0.0;
    double sum_centered = 0.0;
    double sum_var = 0.0;
    for (size_t t = 0; t < t_count; ++t) {
        sum_l += l_vec[t];
        sum_log_r += std::log(static_cast<double>(ranks[t]));
        sum_centered += (l_vec[t] - mus[t]);
        sum_var += vars[t];
    }
    const double inv_t = 1.0 / static_cast<double>(t_count);
    res.ll = sum_l * inv_t;
    const double mean_log_r = sum_log_r * inv_t;
    res.log_rank = -mean_log_r;
    res.lrr = (-res.ll) / std::max(1e-6, mean_log_r);
    res.fast_detectgpt = sum_centered / std::sqrt(sum_var + 1e-12);
    res.lastde = compute_lastde(l_vec.data(), t_count);
    res.lastde_pp = compute_lastde_pp_from_samples(res.lastde, sampled_l);
    return res;
}

// Compute exact per-token CPD statistics from stored Pass-1 log_p (float32)
// and perturbed window logits_q (float32). Skips terms where p_t(v) == 0.0
// (or non-finite log_p) to avoid 0 * inf = NaN.
inline CpdStepStats compute_cpd_step_stats(
    const float* log_p,
    const float* logits_q,
    size_t vocab_size,
    int32_t target
) {
    CpdStepStats out;
    if (vocab_size == 0 || target < 0 || static_cast<size_t>(target) >= vocab_size) {
        return out;
    }

    double max_q = kNegInf;
    for (size_t v = 0; v < vocab_size; ++v) {
        const double zq = static_cast<double>(logits_q[v]);
        if (std::isfinite(zq) && zq > max_q) {
            max_q = zq;
        }
    }
    if (!std::isfinite(max_q)) {
        return out;
    }

    double sum_exp_q = 0.0;
    for (size_t v = 0; v < vocab_size; ++v) {
        const double zq = static_cast<double>(logits_q[v]);
        if (std::isfinite(zq)) {
            sum_exp_q += std::exp(zq - max_q);
        }
    }
    const double lse_q = max_q + std::log(sum_exp_q);

    const double lp_t = static_cast<double>(log_p[target]);
    const double zq_t = static_cast<double>(logits_q[target]);
    const double lq_t = std::isfinite(zq_t) ? (zq_t - lse_q) : kNegInf;
    out.g = lp_t - lq_t;

    double mu = 0.0;
    for (size_t v = 0; v < vocab_size; ++v) {
        const double lp = static_cast<double>(log_p[v]);
        if (!std::isfinite(lp)) {
            continue;
        }
        const double p = std::exp(lp);
        if (p == 0.0) {
            continue;
        }
        const double zq = static_cast<double>(logits_q[v]);
        const double lq = std::isfinite(zq) ? (zq - lse_q) : kNegInf;
        const double delta = lp - lq;
        mu += p * delta;
    }

    double var = 0.0;
    for (size_t v = 0; v < vocab_size; ++v) {
        const double lp = static_cast<double>(log_p[v]);
        if (!std::isfinite(lp)) {
            continue;
        }
        const double p = std::exp(lp);
        if (p == 0.0) {
            continue;
        }
        const double zq = static_cast<double>(logits_q[v]);
        const double lq = std::isfinite(zq) ? (zq - lse_q) : kNegInf;
        const double delta = lp - lq;
        const double diff = delta - mu;
        var += p * diff * diff;
    }

    out.mu = mu;
    out.var = var;
    return out;
}

inline double aggregate_cpd(
    const std::vector<double>& gs,
    const std::vector<double>& mus,
    const std::vector<double>& vars
) {
    if (gs.empty()) {
        return kNaN;
    }
    double sum_centered = 0.0;
    double sum_var = 0.0;
    for (size_t i = 0; i < gs.size(); ++i) {
        sum_centered += (gs[i] - mus[i]);
        sum_var += vars[i];
    }
    return sum_centered / std::sqrt(sum_var + 1e-12);
}

// Helper: enumerate strided CPD windows covering every target t in [k, n_tokens - 1]
// exactly once with local context length in [k, 2*k - 1].
struct CpdWindow {
    size_t start;          // inclusive start token index in full sequence
    size_t end;            // exclusive end token index in full sequence
    size_t local_pos_begin; // first local logit row index to score (inclusive)
    size_t local_pos_end;   // last local logit row index to score (exclusive)
};

inline std::vector<CpdWindow> build_strided_cpd_windows(size_t n_tokens, size_t k) {
    std::vector<CpdWindow> windows;
    if (k == 0 || n_tokens <= k) {
        return windows;
    }
    for (size_t start = 0; start + k < n_tokens; start += k) {
        const size_t end = std::min(n_tokens, start + 2 * k);
        // local pos p predicts token t = start + p + 1.
        // We want t in [start + k, end - 1], so p in [k - 1, end - start - 1).
        windows.push_back(CpdWindow{start, end, k - 1, end - start - 1});
    }
    return windows;
}

} // namespace aigc_metrics
