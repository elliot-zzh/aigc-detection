#include "metrics_math.hpp"
#include "mini_json.hpp"

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct Config {
    std::string model_path;
    uint32_t n_ctx = 2048;
    uint32_t n_batch = 512;
    uint32_t n_ubatch = 512;
    int32_t n_gpu_layers = 99;
    size_t cpd_window = 32;
    std::string cpd_mode = "strided"; // "strided" | "exact" | "none"
    size_t lastde_samples = 100;
    uint64_t seed = 42;
    int32_t max_tokens = -1; // default: n_ctx - 4
    bool test_synthetic = false;
};

struct ChunkPlan {
    size_t win_start = 0;    // first input token index (inclusive)
    size_t win_end = 0;      // last input token index (exclusive, <= n_tokens - 1)
    size_t target_begin = 0; // first target token index to record (inclusive)
    size_t target_end = 0;   // last target token index to record (exclusive)
};

// Build non-overlapping target chunks covering every target t in [1, n_tokens - 1]
// exactly once, with up to `context_tokens` left context tokens.
std::vector<ChunkPlan> plan_sliding_chunks(size_t n_tokens, size_t chunk_tokens, size_t context_tokens) {
    std::vector<ChunkPlan> plans;
    if (n_tokens < 2 || chunk_tokens == 0) {
        return plans;
    }
    const size_t n_targets = n_tokens - 1;
    const size_t n_chunks = (n_targets + chunk_tokens - 1) / chunk_tokens;
    plans.reserve(n_chunks);
    for (size_t c = 0; c < n_chunks; ++c) {
        const size_t target_begin = 1 + c * chunk_tokens;
        const size_t target_end = std::min(n_tokens, target_begin + chunk_tokens);
        const size_t win_start = (target_begin > context_tokens) ? (target_begin - context_tokens) : 0;
        const size_t win_end = target_end - 1; // last logit row predicts target_end - 1
        plans.push_back(ChunkPlan{win_start, win_end, target_begin, target_end});
    }
    return plans;
}

// Fast single-pass exact log_prob and 1-based rank computation (matches compute_step_stats).
inline std::pair<double, int32_t> compute_token_lp_rank(
    const float* logits,
    size_t vocab_size,
    int32_t target
) {
    if (vocab_size == 0 || target < 0 || static_cast<size_t>(target) >= vocab_size) {
        return {aigc_metrics::kNaN, 1};
    }
    double max_logit = aigc_metrics::kNegInf;
    for (size_t v = 0; v < vocab_size; ++v) {
        const double z = static_cast<double>(logits[v]);
        if (std::isfinite(z) && z > max_logit) {
            max_logit = z;
        }
    }
    if (!std::isfinite(max_logit)) {
        return {aigc_metrics::kNaN, 1};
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
    return {target_z - lse, rank};
}

// Sequentially align decoded token pieces against the raw UTF-8 input string.
// Handles BOS/control tokens, byte-fallback split UTF-8 sequences, and leading space prefixes.
std::vector<std::pair<size_t, size_t>> align_piece_spans(
    const std::string& text,
    const std::vector<std::string>& pieces,
    const std::vector<uint8_t>& is_control
) {
    std::vector<std::pair<size_t, size_t>> spans;
    spans.reserve(pieces.size());
    size_t cursor = 0;
    const size_t n_bytes = text.size();

    for (size_t i = 0; i < pieces.size(); ++i) {
        if ((i < is_control.size() && is_control[i]) || pieces[i].empty()) {
            spans.emplace_back(cursor, cursor);
            continue;
        }
        const std::string& p = pieces[i];
        const size_t plen = p.size();

        // Exact sequential match (also covers byte-fallback partial UTF-8 bytes).
        if (cursor + plen <= n_bytes && text.compare(cursor, plen, p) == 0) {
            spans.emplace_back(cursor, cursor + plen);
            cursor += plen;
            continue;
        }

        // Handle SentencePiece leading space prefix at cursor == 0 (or after skipped space).
        if (p[0] == ' ' && plen > 1 && cursor + (plen - 1) <= n_bytes &&
            text.compare(cursor, plen - 1, p, 1, plen - 1) == 0) {
            spans.emplace_back(cursor, cursor + plen - 1);
            cursor += plen - 1;
            continue;
        }

        // Bounded lookahead for minor whitespace/normalization gaps (e.g. \r\n -> \n).
        constexpr size_t kLookahead = 16;
        const size_t search_end = std::min(n_bytes, cursor + kLookahead);
        bool found = false;
        if (cursor < n_bytes) {
            for (size_t pos = cursor + 1; pos + plen <= search_end + plen && pos + plen <= n_bytes; ++pos) {
                if (pos > search_end) break;
                if (text.compare(pos, plen, p) == 0) {
                    spans.emplace_back(pos, pos + plen);
                    cursor = pos + plen;
                    found = true;
                    break;
                }
            }
        }
        if (!found) {
            // Try matching piece with leading space stripped within small lookahead.
            if (p[0] == ' ' && plen > 1 && cursor < n_bytes) {
                const size_t slen = plen - 1;
                for (size_t pos = cursor + 1; pos <= search_end && pos + slen <= n_bytes; ++pos) {
                    if (text.compare(pos, slen, p, 1, slen) == 0) {
                        spans.emplace_back(pos, pos + slen);
                        cursor = pos + slen;
                        found = true;
                        break;
                    }
                }
            }
        }
        if (!found) {
            // Unmatched piece (e.g., normalized/collapsed character): emit zero-width span.
            spans.emplace_back(cursor, cursor);
        }
    }
    return spans;
}

std::string token_to_piece_string(const llama_vocab* vocab, llama_token tok) {
    char stack_buf[128];
    int32_t n = llama_token_to_piece(vocab, tok, stack_buf, sizeof(stack_buf), 0, false);
    if (n >= 0) {
        return std::string(stack_buf, static_cast<size_t>(n));
    }
    int32_t needed = -n;
    std::string out(static_cast<size_t>(needed), '\0');
    int32_t n2 = llama_token_to_piece(vocab, tok, out.data(), needed, 0, false);
    if (n2 < 0) {
        return {};
    }
    out.resize(static_cast<size_t>(n2));
    return out;
}

std::vector<std::pair<size_t, size_t>> align_token_byte_spans(
    const llama_vocab* vocab,
    const std::string& text,
    const std::vector<llama_token>& tokens
) {
    std::vector<std::string> pieces;
    std::vector<uint8_t> is_control;
    pieces.reserve(tokens.size());
    is_control.reserve(tokens.size());
    for (llama_token tok : tokens) {
        bool ctrl = llama_vocab_is_control(vocab, tok);
        is_control.push_back(ctrl ? 1 : 0);
        pieces.push_back(ctrl ? std::string{} : token_to_piece_string(vocab, tok));
    }
    return align_piece_spans(text, pieces, is_control);
}

void write_progress_json(size_t chunk_1based, size_t total_chunks) {
    std::ostringstream oss;
    oss << "{\"event\":\"progress\",\"chunk\":" << chunk_1based
        << ",\"total_chunks\":" << total_chunks << "}\n";
    const std::string out = oss.str();
    std::fwrite(out.data(), 1, out.size(), stdout);
    std::fflush(stdout);
}

void stderr_log_callback(enum ggml_log_level level, const char* text, void* /*user_data*/) {
    (void)level;
    if (text && text[0] != '\0') {
        std::fputs(text, stderr);
        std::fflush(stderr);
    }
}

void print_usage(const char* prog) {
    std::fprintf(
        stderr,
        "Usage: %s --model <gguf_path> [options]\n"
        "       %s --test-synthetic\n"
        "Options:\n"
        "  --model <path>         Path to GGUF model (required unless --test-synthetic)\n"
        "  --n-ctx <int>          Context length (default: 2048; never 0)\n"
        "  --n-gpu-layers <int>   GPU layers (default: 99)\n"
        "  --cpd-window <int>     CPD local window k (default: 32)\n"
        "  --cpd-mode <mode>      strided | exact | none (default: strided)\n"
        "  --lastde-samples <int> Surrogate draws for Lastde++ (default: 100)\n"
        "  --seed <uint64>        RNG seed (default: 42)\n"
        "  --max-tokens <int>     Max tokens per text (default: n_ctx - 4)\n"
        "  --test-synthetic       Run pure C++ math kernels on JSON stdin without loading a model\n",
        prog, prog
    );
}

bool parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("Missing value for ") + name);
            }
            return argv[++i];
        };
        if (arg == "--model") {
            cfg.model_path = need_val("--model");
        } else if (arg == "--n-ctx") {
            long long v = std::stoll(need_val("--n-ctx"));
            if (v <= 0) throw std::runtime_error("--n-ctx must be > 0");
            cfg.n_ctx = static_cast<uint32_t>(v);
        } else if (arg == "--n-gpu-layers") {
            cfg.n_gpu_layers = static_cast<int32_t>(std::stoi(need_val("--n-gpu-layers")));
        } else if (arg == "--cpd-window") {
            long long v = std::stoll(need_val("--cpd-window"));
            if (v <= 0) throw std::runtime_error("--cpd-window must be > 0");
            cfg.cpd_window = static_cast<size_t>(v);
        } else if (arg == "--cpd-mode") {
            cfg.cpd_mode = need_val("--cpd-mode");
            if (cfg.cpd_mode != "strided" && cfg.cpd_mode != "exact" && cfg.cpd_mode != "none") {
                throw std::runtime_error("--cpd-mode must be 'strided', 'exact', or 'none'");
            }
        } else if (arg == "--lastde-samples") {
            long long v = std::stoll(need_val("--lastde-samples"));
            if (v < 0) throw std::runtime_error("--lastde-samples must be >= 0");
            cfg.lastde_samples = static_cast<size_t>(v);
        } else if (arg == "--seed") {
            cfg.seed = std::stoull(need_val("--seed"));
        } else if (arg == "--max-tokens") {
            long long v = std::stoll(need_val("--max-tokens"));
            if (v <= 0) throw std::runtime_error("--max-tokens must be > 0");
            cfg.max_tokens = static_cast<int32_t>(v);
        } else if (arg == "--test-synthetic") {
            cfg.test_synthetic = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }
    if (!cfg.test_synthetic && cfg.model_path.empty()) {
        throw std::runtime_error("--model is required unless --test-synthetic is set");
    }
    return true;
}

void write_result_json(
    const std::string& id,
    size_t n_tokens,
    size_t n_scored,
    size_t n_cpd_scored,
    double latency_ms,
    const aigc_metrics::Pass1Result& p1,
    double cpd,
    const std::string* error,
    const bool* window_coverage_ok = nullptr
) {
    using mini_json::escape_string;
    using mini_json::format_double_or_null;
    std::ostringstream oss;
    oss << "{\"id\":" << escape_string(id)
        << ",\"n_tokens\":" << n_tokens
        << ",\"n_scored\":" << n_scored
        << ",\"n_cpd_scored\":" << n_cpd_scored
        << ",\"latency_ms\":" << format_double_or_null(latency_ms)
        << ",\"metrics\":{"
        << "\"ll\":" << format_double_or_null(p1.ll)
        << ",\"log_rank\":" << format_double_or_null(p1.log_rank)
        << ",\"lrr\":" << format_double_or_null(p1.lrr)
        << ",\"fast_detectgpt\":" << format_double_or_null(p1.fast_detectgpt)
        << ",\"lastde\":" << format_double_or_null(p1.lastde)
        << ",\"lastde_pp\":" << format_double_or_null(p1.lastde_pp)
        << ",\"cpd\":" << format_double_or_null(cpd)
        << "}";
    if (window_coverage_ok != nullptr) {
        oss << ",\"window_coverage_ok\":" << (*window_coverage_ok ? "true" : "false");
    }
    oss << ",\"error\":" << (error ? escape_string(*error) : "null") << "}\n";
    const std::string out = oss.str();
    std::fwrite(out.data(), 1, out.size(), stdout);
    std::fflush(stdout);
}

void write_tokens_result_json(
    const std::string& id,
    size_t n_tokens,
    size_t n_scored,
    size_t n_chunks,
    double latency_ms,
    const aigc_metrics::Pass1Result& p1,
    const std::vector<std::pair<size_t, size_t>>& token_byte_spans,
    const std::vector<size_t>& scored_token_indices,
    const std::vector<double>& log_probs,
    const std::vector<int32_t>& ranks,
    const std::string* error
) {
    using mini_json::escape_string;
    using mini_json::format_double_or_null;
    std::string out;
    out.reserve(256 + token_byte_spans.size() * 14 + scored_token_indices.size() * 26);
    std::ostringstream oss;
    oss << "{\"id\":" << escape_string(id)
        << ",\"n_tokens\":" << n_tokens
        << ",\"n_scored\":" << n_scored
        << ",\"n_cpd_scored\":0"
        << ",\"n_chunks\":" << n_chunks
        << ",\"latency_ms\":" << format_double_or_null(latency_ms)
        << ",\"metrics\":{"
        << "\"ll\":" << format_double_or_null(p1.ll)
        << ",\"log_rank\":" << format_double_or_null(p1.log_rank)
        << ",\"lrr\":" << format_double_or_null(p1.lrr)
        << ",\"fast_detectgpt\":null"
        << ",\"lastde\":" << format_double_or_null(p1.lastde)
        << ",\"lastde_pp\":null"
        << ",\"cpd\":null"
        << "},\"token_byte_spans\":[";
    for (size_t i = 0; i < token_byte_spans.size(); ++i) {
        if (i > 0) oss << ',';
        oss << '[' << token_byte_spans[i].first << ',' << token_byte_spans[i].second << ']';
    }
    oss << "],\"scored_token_indices\":[";
    for (size_t i = 0; i < scored_token_indices.size(); ++i) {
        if (i > 0) oss << ',';
        oss << scored_token_indices[i];
    }
    oss << "],\"log_probs\":[";
    oss << std::setprecision(9);
    for (size_t i = 0; i < log_probs.size(); ++i) {
        if (i > 0) oss << ',';
        const double lp = log_probs[i];
        if (std::isfinite(lp)) {
            oss << lp;
        } else {
            oss << "null";
        }
    }
    oss << "],\"ranks\":[";
    for (size_t i = 0; i < ranks.size(); ++i) {
        if (i > 0) oss << ',';
        oss << ranks[i];
    }
    oss << "],\"error\":" << (error ? escape_string(*error) : "null") << "}\n";
    out = oss.str();
    std::fwrite(out.data(), 1, out.size(), stdout);
    std::fflush(stdout);
}

bool verify_strided_windows(size_t n_tokens, size_t k) {
    if (k == 0 || n_tokens <= k) return true;
    auto windows = aigc_metrics::build_strided_cpd_windows(n_tokens, k);
    std::vector<int> counts(n_tokens, 0);
    for (const auto& w : windows) {
        for (size_t lp = w.local_pos_begin; lp < w.local_pos_end; ++lp) {
            size_t ctx_len = lp + 1;
            if (ctx_len < k || ctx_len >= 2 * k) return false;
            size_t t = w.start + lp + 1;
            if (t < k || t >= n_tokens) return false;
            counts[t] += 1;
        }
    }
    for (size_t t = 0; t < k; ++t) {
        if (counts[t] != 0) return false;
    }
    for (size_t t = k; t < n_tokens; ++t) {
        if (counts[t] != 1) return false;
    }
    return true;
}

int run_synthetic_mode() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        auto t0 = std::chrono::steady_clock::now();
        aigc_metrics::Pass1Result p1;
        double cpd = aigc_metrics::kNaN;
        size_t n_scored = 0;
        size_t n_cpd = 0;
        bool win_ok = true;
        bool has_win_ok = false;
        try {
            auto root = mini_json::parse(line);
            const auto* mode_v = root.find("mode");
            if (mode_v && mode_v->is_string() && mode_v->as_string() == "align_tokens") {
                const auto* text_v = root.find("text");
                const auto* pieces_v = root.find("pieces");
                const auto* ctrl_v = root.find("is_control");
                if (!text_v || !text_v->is_string() || !pieces_v || !pieces_v->is_array()) {
                    throw std::runtime_error("align_tokens requires 'text' string and 'pieces' array");
                }
                std::vector<std::string> pieces;
                for (const auto& pv : pieces_v->as_array()) {
                    pieces.push_back(pv.as_string());
                }
                std::vector<uint8_t> is_ctrl(pieces.size(), 0);
                if (ctrl_v && ctrl_v->is_array()) {
                    const auto& ca = ctrl_v->as_array();
                    for (size_t i = 0; i < ca.size() && i < is_ctrl.size(); ++i) {
                        is_ctrl[i] = ca[i].as_bool() ? 1 : 0;
                    }
                }
                auto spans = align_piece_spans(text_v->as_string(), pieces, is_ctrl);
                std::ostringstream oss;
                oss << "{\"token_byte_spans\":[";
                for (size_t i = 0; i < spans.size(); ++i) {
                    if (i > 0) oss << ',';
                    oss << '[' << spans[i].first << ',' << spans[i].second << ']';
                }
                oss << "],\"error\":null}\n";
                const std::string out = oss.str();
                std::fwrite(out.data(), 1, out.size(), stdout);
                std::fflush(stdout);
                continue;
            }
            if (mode_v && mode_v->is_string() && mode_v->as_string() == "plan_chunks") {
                const size_t n_tok = static_cast<size_t>(root.find("n_tokens")->as_i64());
                const size_t chunk_tok = static_cast<size_t>(root.find("chunk_tokens")->as_i64());
                const size_t ctx_tok = static_cast<size_t>(root.find("context_tokens")->as_i64());
                auto plans = plan_sliding_chunks(n_tok, chunk_tok, ctx_tok);
                std::ostringstream oss;
                oss << "{\"n_chunks\":" << plans.size() << ",\"chunks\":[";
                for (size_t i = 0; i < plans.size(); ++i) {
                    if (i > 0) oss << ',';
                    oss << "{\"win_start\":" << plans[i].win_start
                        << ",\"win_end\":" << plans[i].win_end
                        << ",\"target_begin\":" << plans[i].target_begin
                        << ",\"target_end\":" << plans[i].target_end << '}';
                }
                oss << "],\"error\":null}\n";
                const std::string out = oss.str();
                std::fwrite(out.data(), 1, out.size(), stdout);
                std::fflush(stdout);
                continue;
            }
            if (mode_v && mode_v->is_string() && mode_v->as_string() == "neginf_smoke") {
                const float neg_inf = -std::numeric_limits<float>::infinity();
                const size_t t_len = 8;
                const size_t vocab = 4;
                std::vector<double> l_vec(t_len), mus(t_len), vars(t_len);
                std::vector<int32_t> ranks(t_len);
                std::vector<double> log_p_f64(vocab);
                std::vector<float> log_p_f32(vocab);
                std::vector<double> gs, c_mus, c_vars;
                for (size_t t = 0; t < t_len; ++t) {
                    float row[4] = {
                        static_cast<float>(3.0 + 0.1 * t),
                        static_cast<float>(1.0 - 0.1 * t),
                        neg_inf,
                        neg_inf,
                    };
                    auto st = aigc_metrics::compute_step_stats(row, vocab, 0, log_p_f32.data(), log_p_f64.data());
                    auto fast = compute_token_lp_rank(row, vocab, 0);
                    if (std::abs(fast.first - st.log_prob) > 1e-12 || fast.second != st.rank) {
                        throw std::runtime_error("compute_token_lp_rank parity mismatch");
                    }
                    l_vec[t] = st.log_prob;
                    ranks[t] = st.rank;
                    mus[t] = st.mu;
                    vars[t] = st.var;
                    if (t >= 4) {
                        float row_q[4] = {1.0f, 2.0f, neg_inf, 0.0f};
                        auto cst = aigc_metrics::compute_cpd_step_stats(log_p_f32.data(), row_q, vocab, 0);
                        gs.push_back(cst.g);
                        c_mus.push_back(cst.mu);
                        c_vars.push_back(cst.var);
                    }
                }
                std::vector<std::vector<float>> empty_samples;
                p1 = aigc_metrics::aggregate_pass1(l_vec, ranks, mus, vars, empty_samples);
                cpd = aigc_metrics::aggregate_cpd(gs, c_mus, c_vars);
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                write_result_json("neginf_smoke", t_len + 1, t_len, gs.size(), ms, p1, cpd, nullptr);
                continue;
            }

            const auto* lp_arr_v = root.find("logits_p");
            const auto* tgt_arr_v = root.find("targets");
            if (!lp_arr_v || !lp_arr_v->is_array() || !tgt_arr_v || !tgt_arr_v->is_array()) {
                throw std::runtime_error("Synthetic input requires 'logits_p' and 'targets' arrays");
            }
            const auto& lp_arr = lp_arr_v->as_array();
            const auto& tgt_arr = tgt_arr_v->as_array();
            n_scored = lp_arr.size();
            if (tgt_arr.size() != n_scored || n_scored == 0) {
                throw std::runtime_error("logits_p and targets must have equal non-zero length");
            }
            const size_t vocab = lp_arr[0].as_array().size();
            std::vector<float> flat_p(n_scored * vocab);
            std::vector<int32_t> targets(n_scored);
            for (size_t t = 0; t < n_scored; ++t) {
                const auto& row = lp_arr[t].as_array();
                if (row.size() != vocab) {
                    throw std::runtime_error("Inconsistent vocab size in logits_p");
                }
                for (size_t v = 0; v < vocab; ++v) {
                    flat_p[t * vocab + v] = static_cast<float>(row[v].as_double());
                }
                targets[t] = static_cast<int32_t>(tgt_arr[t].as_i64());
            }

            size_t k_samples = 0;
            uint64_t seed = 42;
            if (const auto* ks = root.find("lastde_samples")) {
                k_samples = static_cast<size_t>(ks->as_i64());
            }
            if (const auto* sd = root.find("seed")) {
                seed = static_cast<uint64_t>(sd->as_i64());
            }

            std::vector<std::vector<float>> sampled_l;
            bool provided_samples = false;
            if (const auto* sl = root.find("sampled_l")) {
                provided_samples = true;
                const auto& rows = sl->as_array();
                sampled_l.resize(rows.size());
                for (size_t j = 0; j < rows.size(); ++j) {
                    const auto& r = rows[j].as_array();
                    sampled_l[j].resize(r.size());
                    for (size_t t = 0; t < r.size(); ++t) {
                        sampled_l[j][t] = static_cast<float>(r[t].as_double());
                    }
                }
            } else if (k_samples > 0) {
                sampled_l.assign(k_samples, std::vector<float>(n_scored, 0.0f));
            }

            std::mt19937_64 rng(seed);
            std::vector<std::pair<double, size_t>> uniforms_buf;
            std::vector<double> l_vec(n_scored), mus(n_scored), vars(n_scored);
            std::vector<int32_t> ranks(n_scored);
            std::vector<float> stored_log_p(n_scored * vocab);
            std::vector<double> row_log_p_f64(vocab);

            for (size_t t = 0; t < n_scored; ++t) {
                auto st = aigc_metrics::compute_step_stats(
                    flat_p.data() + t * vocab,
                    vocab,
                    targets[t],
                    stored_log_p.data() + t * vocab,
                    (!provided_samples && k_samples > 0) ? row_log_p_f64.data() : nullptr
                );
                l_vec[t] = st.log_prob;
                ranks[t] = st.rank;
                mus[t] = st.mu;
                vars[t] = st.var;
                if (!provided_samples && k_samples > 0) {
                    aigc_metrics::sample_surrogate_log_probs_step(
                        row_log_p_f64.data(), vocab, k_samples, t, rng, sampled_l, uniforms_buf
                    );
                }
            }
            p1 = aigc_metrics::aggregate_pass1(l_vec, ranks, mus, vars, sampled_l);

            if (const auto* lq_v = root.find("logits_q")) {
                const auto* ci_v = root.find("cpd_indices");
                if (!ci_v || !ci_v->is_array()) {
                    throw std::runtime_error("cpd_indices array required when logits_q is given");
                }
                const auto& lq_arr = lq_v->as_array();
                const auto& ci_arr = ci_v->as_array();
                n_cpd = lq_arr.size();
                if (ci_arr.size() != n_cpd) {
                    throw std::runtime_error("logits_q and cpd_indices length mismatch");
                }
                std::vector<float> row_q(vocab);
                std::vector<double> gs(n_cpd), c_mus(n_cpd), c_vars(n_cpd);
                for (size_t i = 0; i < n_cpd; ++i) {
                    const size_t p_idx = static_cast<size_t>(ci_arr[i].as_i64());
                    const auto& rq = lq_arr[i].as_array();
                    for (size_t v = 0; v < vocab; ++v) {
                        row_q[v] = static_cast<float>(rq[v].as_double());
                    }
                    auto cst = aigc_metrics::compute_cpd_step_stats(
                        stored_log_p.data() + p_idx * vocab,
                        row_q.data(),
                        vocab,
                        targets[p_idx]
                    );
                    gs[i] = cst.g;
                    c_mus[i] = cst.mu;
                    c_vars[i] = cst.var;
                }
                cpd = aigc_metrics::aggregate_cpd(gs, c_mus, c_vars);
            }

            if (const auto* wt = root.find("n_tokens_window_test")) {
                has_win_ok = true;
                size_t k = 16;
                if (const auto* cw = root.find("cpd_window")) {
                    k = static_cast<size_t>(cw->as_i64());
                }
                size_t n_tok = static_cast<size_t>(wt->as_i64());
                win_ok = verify_strided_windows(n_tok, k)
                    && verify_strided_windows(k + 1, k)
                    && verify_strided_windows(2 * k, k)
                    && verify_strided_windows(2 * k + 1, k)
                    && verify_strided_windows(k, k);
            }

            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            write_result_json(
                "synthetic", n_scored + 1, n_scored, n_cpd, ms, p1, cpd, nullptr,
                has_win_ok ? &win_ok : nullptr
            );
        } catch (const std::exception& e) {
            std::string err = e.what();
            write_result_json("synthetic", 0, 0, 0, 0.0, p1, cpd, &err);
        }
    }
    return 0;
}

std::vector<llama_token> tokenize_text(const llama_vocab* vocab, const std::string& text) {
    int32_t needed = llama_tokenize(
        vocab, text.c_str(), static_cast<int32_t>(text.size()), nullptr, 0, true, false
    );
    if (needed == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("Tokenization overflow");
    }
    int32_t cap = (needed < 0) ? -needed : needed;
    if (cap <= 0) {
        return {};
    }
    std::vector<llama_token> tokens(static_cast<size_t>(cap));
    int32_t n = llama_tokenize(
        vocab, text.c_str(), static_cast<int32_t>(text.size()), tokens.data(), cap, true, false
    );
    if (n < 0) {
        throw std::runtime_error("Tokenization failed");
    }
    tokens.resize(static_cast<size_t>(n));
    return tokens;
}

int decode_chunk(
    llama_context* ctx,
    llama_batch_ext* batch,
    const llama_token* tokens,
    size_t n_tokens,
    llama_pos pos_offset,
    const uint8_t* logits_mask = nullptr
) {
    llama_batch_ext_clear(batch);
    for (size_t i = 0; i < n_tokens; ++i) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (idx < 0) {
            return idx;
        }
        llama_pos pos = pos_offset + static_cast<llama_pos>(i);
        llama_batch_ext_set_pos(batch, idx, &pos);
        llama_batch_ext_set_output_logits(batch, idx, logits_mask ? (logits_mask[i] != 0) : true);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
}

} // namespace

int main(int argc, char** argv) {
    Config cfg;
    try {
        parse_args(argc, argv, cfg);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        print_usage(argv[0]);
        return 2;
    }

    if (cfg.test_synthetic) {
        return run_synthetic_mode();
    }

    llama_log_set(stderr_log_callback, nullptr);
    llama_backend_init();

    auto load_t0 = std::chrono::steady_clock::now();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = cfg.n_gpu_layers;

    llama_model* model = llama_model_load_from_file(cfg.model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Error: failed to load model %s\n", cfg.model_path.c_str());
        llama_backend_free();
        return 1;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = cfg.n_ctx;         // CRITICAL: never leave 0!
    cparams.n_batch = cfg.n_batch;     // 512
    cparams.n_ubatch = cfg.n_ubatch;   // 512
    cparams.n_seq_max = 1;

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Error: failed to create llama context (n_ctx=%u)\n", cfg.n_ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    const size_t vocab_size = static_cast<size_t>(llama_vocab_n_tokens(vocab));
    const size_t max_win = static_cast<size_t>(cfg.n_ctx > 4 ? cfg.n_ctx - 4 : 1);
    const size_t max_tok = (cfg.max_tokens > 0)
        ? std::min(static_cast<size_t>(cfg.max_tokens), max_win)
        : max_win;

    char arch_buf[128] = "unknown";
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));

    auto load_t1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(load_t1 - load_t0).count();
    std::fprintf(
        stderr,
        "[logit_scorer] loaded model arch=%s vocab=%zu n_ctx=%u n_batch=%u n_gpu_layers=%d "
        "add_bos=%d bos=%d max_tokens=%zu cpd_window=%zu cpd_mode=%s lastde_samples=%zu load_ms=%.1f\n",
        arch_buf,
        vocab_size,
        cfg.n_ctx,
        cfg.n_batch,
        cfg.n_gpu_layers,
        llama_vocab_get_add_bos(vocab) ? 1 : 0,
        static_cast<int>(llama_vocab_bos(vocab)),
        max_tok,
        cfg.cpd_window,
        cfg.cpd_mode.c_str(),
        cfg.lastde_samples,
        load_ms
    );
    std::fflush(stderr);

    llama_batch_ext* batch = llama_batch_ext_init(ctx);
    if (!batch) {
        std::fprintf(stderr, "Error: llama_batch_ext_init failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // Reusable scratch buffers
    std::vector<double> row_log_p_f64(vocab_size);
    std::vector<std::pair<double, size_t>> uniforms_buf;
    std::vector<float> stored_log_p; // only for target positions t in [cpd_window, N - 1]
    std::vector<uint8_t> logits_mask;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.find_first_not_of(" \t\r\n") == std::string::npos) {
            continue;
        }
        auto t0 = std::chrono::steady_clock::now();
        std::string sample_id;
        bool return_tokens = false;
        aigc_metrics::Pass1Result p1;
        double cpd = aigc_metrics::kNaN;
        size_t n_tokens = 0;
        size_t n_scored = 0;
        size_t n_cpd_scored = 0;

        try {
            auto root = mini_json::parse(line);
            const auto* id_v = root.find("id");
            const auto* text_v = root.find("text");
            sample_id = (id_v && id_v->is_string()) ? id_v->as_string() : "";
            if (!text_v || !text_v->is_string()) {
                throw std::runtime_error("Input JSON must contain string field 'text'");
            }
            const std::string& text = text_v->as_string();

            if (const auto* rt_v = root.find("return_tokens"); rt_v && rt_v->is_bool()) {
                return_tokens = rt_v->as_bool();
            }
            bool stream_progress = false;
            if (const auto* sp_v = root.find("stream_progress"); sp_v && sp_v->is_bool()) {
                stream_progress = sp_v->as_bool();
            }

            if (return_tokens) {
                int64_t chunk_tokens_i = 320;
                int64_t context_tokens_i = 64;
                if (const auto* ct_v = root.find("chunk_tokens"); ct_v && ct_v->is_number()) {
                    chunk_tokens_i = ct_v->as_i64();
                }
                if (const auto* ctx_v = root.find("context_tokens"); ctx_v && ctx_v->is_number()) {
                    context_tokens_i = ctx_v->as_i64();
                }
                if (chunk_tokens_i < 1 || context_tokens_i < 0 ||
                    static_cast<size_t>(chunk_tokens_i + context_tokens_i) > max_win) {
                    throw std::runtime_error(
                        "Invalid chunk_tokens/context_tokens: require chunk_tokens >= 1, context_tokens >= 0, "
                        "and chunk_tokens + context_tokens <= n_ctx - 4"
                    );
                }
                const size_t chunk_tokens = static_cast<size_t>(chunk_tokens_i);
                const size_t context_tokens = static_cast<size_t>(context_tokens_i);

                // Do NOT truncate tokens in return_tokens mode.
                auto tokens = tokenize_text(vocab, text);
                n_tokens = tokens.size();
                auto byte_spans = align_token_byte_spans(vocab, text, tokens);
                if (n_tokens < 2) {
                    std::string err = "too_few_tokens";
                    auto t1 = std::chrono::steady_clock::now();
                    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    write_tokens_result_json(sample_id, n_tokens, 0, 0, ms, p1, byte_spans, {}, {}, {}, &err);
                    continue;
                }

                auto plans = plan_sliding_chunks(n_tokens, chunk_tokens, context_tokens);
                const size_t n_chunks = plans.size();
                const size_t n_targets = n_tokens - 1;
                n_scored = n_targets;

                std::vector<size_t> scored_indices;
                std::vector<double> log_probs;
                std::vector<int32_t> ranks;
                scored_indices.reserve(n_targets);
                log_probs.reserve(n_targets);
                ranks.reserve(n_targets);

                for (size_t ci = 0; ci < n_chunks; ++ci) {
                    const auto& pl = plans[ci];
                    llama_memory_clear(llama_get_memory(ctx), true);
                    const size_t win_len = pl.win_end - pl.win_start;
                    for (size_t off = 0; off < win_len; off += cfg.n_batch) {
                        const size_t sub_len = std::min(static_cast<size_t>(cfg.n_batch), win_len - off);
                        logits_mask.resize(sub_len);
                        for (size_t i = 0; i < sub_len; ++i) {
                            const size_t target_pos = pl.win_start + off + i + 1;
                            logits_mask[i] = (target_pos >= pl.target_begin && target_pos < pl.target_end) ? 1 : 0;
                        }
                        int rc = decode_chunk(
                            ctx, batch, tokens.data() + pl.win_start + off, sub_len,
                            static_cast<llama_pos>(off), logits_mask.data()
                        );
                        if (rc != 0) {
                            throw std::runtime_error(
                                "Sliding-window llama_process failed with code " + std::to_string(rc)
                            );
                        }
                        for (size_t i = 0; i < sub_len; ++i) {
                            if (!logits_mask[i]) continue;
                            const size_t target_pos = pl.win_start + off + i + 1;
                            const float* logits = llama_get_logits_ith(ctx, static_cast<int32_t>(i));
                            if (!logits) {
                                throw std::runtime_error("llama_get_logits_ith returned NULL in sliding window");
                            }
                            auto [lp, rk] = compute_token_lp_rank(logits, vocab_size, tokens[target_pos]);
                            scored_indices.push_back(target_pos);
                            log_probs.push_back(lp);
                            ranks.push_back(rk);
                        }
                    }
                    if (stream_progress) {
                        write_progress_json(ci + 1, n_chunks);
                    }
                }

                llama_memory_clear(llama_get_memory(ctx), true);

                // Populate aggregate Pass-1 summary metrics (ll, log_rank, lrr, lastde)
                double sum_l = 0.0;
                double sum_log_r = 0.0;
                size_t finite_cnt = 0;
                for (size_t i = 0; i < log_probs.size(); ++i) {
                    if (std::isfinite(log_probs[i])) {
                        sum_l += log_probs[i];
                        sum_log_r += std::log(static_cast<double>(ranks[i]));
                        ++finite_cnt;
                    }
                }
                if (finite_cnt > 0) {
                    const double inv_t = 1.0 / static_cast<double>(finite_cnt);
                    p1.ll = sum_l * inv_t;
                    const double mean_log_r = sum_log_r * inv_t;
                    p1.log_rank = -mean_log_r;
                    p1.lrr = (-p1.ll) / std::max(1e-6, mean_log_r);
                    p1.lastde = aigc_metrics::compute_lastde(log_probs.data(), log_probs.size());
                }

                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                write_tokens_result_json(
                    sample_id, n_tokens, scored_indices.size(), n_chunks, ms,
                    p1, byte_spans, scored_indices, log_probs, ranks, nullptr
                );
                continue;
            }

            // Standard fixed-length mode (100% backwards-compatible)
            auto tokens = tokenize_text(vocab, text);
            if (tokens.size() > max_tok) {
                tokens.resize(max_tok);
            }
            n_tokens = tokens.size();
            if (n_tokens < 2) {
                std::string err = "too_few_tokens";
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                write_result_json(sample_id, n_tokens, 0, 0, ms, p1, cpd, &err);
                continue;
            }

            const size_t n_targets = n_tokens - 1;
            n_scored = n_targets;
            const size_t k = cfg.cpd_window;
            const bool do_cpd = (cfg.cpd_mode != "none") && (n_tokens > k);
            const size_t n_cpd_rows = do_cpd ? (n_tokens - k) : 0;

            constexpr size_t kMaxCpdStoreBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
            if (do_cpd) {
                size_t needed_bytes = n_cpd_rows * vocab_size * sizeof(float);
                if (needed_bytes > kMaxCpdStoreBytes) {
                    throw std::runtime_error(
                        "CPD log_p buffer would exceed 4 GiB limit; reduce --n-ctx or --max-tokens"
                    );
                }
                stored_log_p.resize(n_cpd_rows * vocab_size);
            }

            std::vector<double> l_vec(n_targets), mus(n_targets), vars(n_targets);
            std::vector<int32_t> ranks(n_targets);
            std::vector<std::vector<float>> sampled_l;
            if (cfg.lastde_samples > 0) {
                sampled_l.assign(cfg.lastde_samples, std::vector<float>(n_targets, 0.0f));
            }
            std::mt19937_64 rng(cfg.seed);

            // Pass 1: full prefix decode in chunks of n_batch
            llama_memory_clear(llama_get_memory(ctx), true);
            for (size_t offset = 0; offset < n_tokens; offset += cfg.n_batch) {
                const size_t chunk = std::min(static_cast<size_t>(cfg.n_batch), n_tokens - offset);
                int rc = decode_chunk(ctx, batch, tokens.data() + offset, chunk, static_cast<llama_pos>(offset));
                if (rc != 0) {
                    throw std::runtime_error("Pass 1 llama_process failed with code " + std::to_string(rc));
                }
                for (size_t i = 0; i < chunk; ++i) {
                    const size_t src_pos = offset + i;
                    const size_t target_pos = src_pos + 1;
                    if (target_pos >= n_tokens) {
                        continue; // last token has no target
                    }
                    const size_t step = src_pos; // in [0, n_targets - 1]
                    const float* logits = llama_get_logits_ith(ctx, static_cast<int32_t>(i));
                    if (!logits) {
                        throw std::runtime_error("llama_get_logits_ith returned NULL in Pass 1");
                    }
                    float* out_lp = nullptr;
                    if (do_cpd && target_pos >= k) {
                        out_lp = stored_log_p.data() + (target_pos - k) * vocab_size;
                    }
                    auto st = aigc_metrics::compute_step_stats(
                        logits,
                        vocab_size,
                        tokens[target_pos],
                        out_lp,
                        (cfg.lastde_samples > 0) ? row_log_p_f64.data() : nullptr
                    );
                    l_vec[step] = st.log_prob;
                    ranks[step] = st.rank;
                    mus[step] = st.mu;
                    vars[step] = st.var;
                    if (cfg.lastde_samples > 0) {
                        aigc_metrics::sample_surrogate_log_probs_step(
                            row_log_p_f64.data(), vocab_size, cfg.lastde_samples, step,
                            rng, sampled_l, uniforms_buf
                        );
                    }
                }
            }

            p1 = aigc_metrics::aggregate_pass1(l_vec, ranks, mus, vars, sampled_l);

            // Pass 2: CPD
            if (do_cpd) {
                std::vector<double> c_gs;
                std::vector<double> c_mus;
                std::vector<double> c_vars;
                c_gs.reserve(n_cpd_rows);
                c_mus.reserve(n_cpd_rows);
                c_vars.reserve(n_cpd_rows);

                if (cfg.cpd_mode == "strided") {
                    auto windows = aigc_metrics::build_strided_cpd_windows(n_tokens, k);
                    for (const auto& w : windows) {
                        llama_memory_clear(llama_get_memory(ctx), true);
                        const size_t wlen = w.end - w.start;
                        for (size_t off = 0; off < wlen; off += cfg.n_batch) {
                            const size_t chunk = std::min(static_cast<size_t>(cfg.n_batch), wlen - off);
                            int rc = decode_chunk(
                                ctx, batch, tokens.data() + w.start + off, chunk, static_cast<llama_pos>(off)
                            );
                            if (rc != 0) {
                                throw std::runtime_error(
                                    "CPD strided llama_process failed with code " + std::to_string(rc)
                                );
                            }
                            for (size_t i = 0; i < chunk; ++i) {
                                const size_t local_pos = off + i;
                                if (local_pos < w.local_pos_begin || local_pos >= w.local_pos_end) {
                                    continue;
                                }
                                const size_t target_pos = w.start + local_pos + 1;
                                const float* logits_q = llama_get_logits_ith(ctx, static_cast<int32_t>(i));
                                if (!logits_q) {
                                    throw std::runtime_error("llama_get_logits_ith returned NULL in CPD");
                                }
                                const float* log_p_row = stored_log_p.data() + (target_pos - k) * vocab_size;
                                auto cst = aigc_metrics::compute_cpd_step_stats(
                                    log_p_row, logits_q, vocab_size, tokens[target_pos]
                                );
                                c_gs.push_back(cst.g);
                                c_mus.push_back(cst.mu);
                                c_vars.push_back(cst.var);
                            }
                        }
                    }
                } else {
                    for (size_t target_pos = k; target_pos < n_tokens; ++target_pos) {
                        llama_memory_clear(llama_get_memory(ctx), true);
                        const size_t start = target_pos - k;
                        for (size_t off = 0; off < k; off += cfg.n_batch) {
                            const size_t chunk = std::min(static_cast<size_t>(cfg.n_batch), k - off);
                            int rc = decode_chunk(
                                ctx, batch, tokens.data() + start + off, chunk, static_cast<llama_pos>(off)
                            );
                            if (rc != 0) {
                                throw std::runtime_error(
                                    "CPD exact llama_process failed with code " + std::to_string(rc)
                                );
                            }
                            if (off + chunk == k) {
                                const float* logits_q = llama_get_logits_ith(
                                    ctx, static_cast<int32_t>(chunk - 1)
                                );
                                if (!logits_q) {
                                    throw std::runtime_error("llama_get_logits_ith returned NULL in exact CPD");
                                }
                                const float* log_p_row = stored_log_p.data() + (target_pos - k) * vocab_size;
                                auto cst = aigc_metrics::compute_cpd_step_stats(
                                    log_p_row, logits_q, vocab_size, tokens[target_pos]
                                );
                                c_gs.push_back(cst.g);
                                c_mus.push_back(cst.mu);
                                c_vars.push_back(cst.var);
                            }
                        }
                    }
                }

                n_cpd_scored = c_gs.size();
                cpd = aigc_metrics::aggregate_cpd(c_gs, c_mus, c_vars);
            }

            llama_memory_clear(llama_get_memory(ctx), true);

            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            write_result_json(sample_id, n_tokens, n_scored, n_cpd_scored, ms, p1, cpd, nullptr);
        } catch (const std::exception& e) {
            llama_memory_clear(llama_get_memory(ctx), true);
            std::string err = e.what();
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (return_tokens) {
                write_tokens_result_json(sample_id, n_tokens, n_scored, 0, ms, p1, {}, {}, {}, {}, &err);
            } else {
                write_result_json(sample_id, n_tokens, n_scored, n_cpd_scored, ms, p1, cpd, &err);
            }
        }
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
