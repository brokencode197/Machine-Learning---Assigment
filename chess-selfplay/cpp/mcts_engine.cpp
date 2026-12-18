/**
 * [CORE] KataGo-style Flat-Arena C++17 Bitboard & MCTS Engine.
 *
 * - Zero libtorch dependency (pure pybind11 buffer protocol + STL + OpenMP).
 * - Flat Arena allocation per GameSlot (no per-node new/delete).
 * - Playout Cap Randomization (PCR) + Tree Reuse safety.
 * - Root Forced Playouts + Policy Target Pruning.
 * - First Play Urgency (FPU) reduction.
 * - Full history ring buffer passed to codec::encode_board_into().
 * - Auxiliary targets (outcome_z, wdl_target, sparse pi, sparse next_pi).
 */

#include <omp.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "codec.hpp"
#include "third_party/chess.hpp"

namespace py = pybind11;

namespace mcts {

inline constexpr uint8_t FLAG_EXPANDED = 1 << 0;
inline constexpr uint8_t FLAG_TERMINAL = 1 << 1;

struct alignas(4) MCTSNode {
    int32_t parent_idx = -1;
    int32_t first_child = -1;
    uint16_t num_children = 0;
    uint16_t move_raw = 0;
    int32_t action_id = -1;
    uint32_t visits = 0;
    float value_sum = 0.0f;
    float prior = 0.0f;
    float nn_value = 0.0f;
    uint8_t flags = 0;
    int8_t terminal_result = 0;  // -1 loss, 0 draw, +1 win (from THIS node's STM perspective)
    uint8_t pad[2] = {0, 0};

    [[nodiscard]] bool is_expanded() const noexcept { return (flags & FLAG_EXPANDED) != 0; }
    [[nodiscard]] bool is_terminal() const noexcept { return (flags & FLAG_TERMINAL) != 0; }
};

static_assert(sizeof(MCTSNode) <= 40, "MCTSNode must remain compact (<= 40 bytes)");

struct EngineConfig {
    int num_games = 64;
    int n_full = 400;
    int n_fast = 64;
    float p_full = 0.25f;
    float c_puct = 1.5f;
    float fpu_reduction = 0.2f;
    float root_fpu_reduction = 0.0f;
    float dirichlet_alpha = 0.3f;
    float dirichlet_eps = 0.25f;
    bool enable_forced_playouts = true;
    float forced_playout_k = 2.0f;
    bool enable_policy_pruning = true;
    int temp_moves = 30;
    float opening_temperature = 1.0f;
    int max_game_plies = 400;
    int initial_arena_reserve = 8192;
    int max_arena_shrink_cap = 65536;
    uint64_t seed = 42;
};

struct RecordedSample {
    std::vector<codec::InputScalar> state;  // NUM_PLANES * 64
    std::vector<int32_t> pi_indices;
    std::vector<float> pi_probs;
    int ply = 0;
    bool stm_white = true;
};

struct CompletedSample {
    std::vector<codec::InputScalar> state;
    std::vector<int32_t> pi_indices;
    std::vector<float> pi_probs;
    std::vector<int32_t> next_pi_indices;
    std::vector<float> next_pi_probs;
    uint8_t has_next_pi = 0;
    float outcome_z = 0.0f;   // [-1, 0, +1] from sample's STM perspective
    uint8_t wdl_target = 1;   // 0=loss, 1=draw, 2=win from sample's STM perspective
};

struct EngineStats {
    uint64_t total_games_finished = 0;
    uint64_t total_moves_played = 0;
    uint64_t total_nn_evals = 0;
    uint64_t total_full_searches = 0;
    uint64_t total_fast_searches = 0;
    uint64_t white_wins = 0;
    uint64_t black_wins = 0;
    uint64_t draws = 0;
};

struct GameSlot {
    chess::Board root_board;
    std::vector<uint64_t> hash_history;
    std::vector<chess::Move> move_history;
    int game_ply = 0;

    std::vector<MCTSNode> arena;
    std::vector<MCTSNode> arena_scratch;
    std::mt19937_64 rng;

    // Current move search state
    bool move_initialized = false;
    bool is_full_search = false;
    int target_visits = 0;
    bool dirichlet_applied = false;
    std::vector<codec::InputScalar> root_encoded_state;

    // Pending NN evaluation
    bool pending_eval = false;
    int pending_batch_idx = -1;
    int32_t pending_leaf_idx = -1;
    std::vector<int32_t> pending_path;
    chess::Board pending_board;

    // Training trajectory buffer for active game
    std::vector<RecordedSample> game_samples;
    std::vector<CompletedSample> completed_queue;

    // Per-slot statistics (merged without locks)
    EngineStats stats;
};

[[nodiscard]] inline int count_hash_occurrences(const std::vector<uint64_t>& base_hashes,
                                                const std::vector<uint64_t>& path_hashes,
                                                uint64_t target_hash) noexcept {
    int cnt = 0;
    for (uint64_t h : base_hashes) {
        if (h == target_hash) {
            ++cnt;
        }
    }
    for (uint64_t h : path_hashes) {
        if (h == target_hash) {
            ++cnt;
        }
    }
    return cnt;
}

[[nodiscard]] inline codec::BoardHistory build_board_history(
    const std::vector<chess::Move>& base_moves,
    const std::vector<chess::Move>& path_moves,
    int repetition_count) noexcept {
    codec::BoardHistory bh;
    bh.repetition_count = repetition_count;
    int idx = 0;
    for (int i = static_cast<int>(path_moves.size()) - 1;
         i >= 0 && idx < codec::HISTORY_LEN;
         --i) {
        bh.moves[idx++] = path_moves[i];
    }
    for (int i = static_cast<int>(base_moves.size()) - 1;
         i >= 0 && idx < codec::HISTORY_LEN;
         --i) {
        bh.moves[idx++] = base_moves[i];
    }
    bh.count = idx;
    return bh;
}

/**
 * Check terminal status for `board` given total repetition count (`rep_count`, where
 * 1 = first occurrence, 3 = threefold repetition).
 * Returns {is_terminal, value_for_stm} where value_for_stm is -1.0 (checkmate) or 0.0 (draw).
 */
[[nodiscard]] inline std::pair<bool, float> evaluate_terminal(const chess::Board& board,
                                                              int rep_count,
                                                              chess::Movelist& out_legal) {
    out_legal.clear();
    if (board.isInsufficientMaterial()) {
        return {true, 0.0f};
    }
    if (rep_count >= 3) {
        return {true, 0.0f};
    }
    chess::movegen::legalmoves(out_legal, board);
    if (out_legal.empty()) {
        if (board.inCheck()) {
            return {true, -1.0f};
        }
        return {true, 0.0f};
    }
    if (board.isHalfMoveDraw()) {
        return {true, 0.0f};
    }
    return {false, 0.0f};
}

class SelfPlayEngine {
public:
    explicit SelfPlayEngine(const EngineConfig& cfg) : cfg_(cfg) {
        if (cfg_.num_games <= 0) {
            throw std::invalid_argument("num_games must be > 0");
        }
        slots_.resize(static_cast<size_t>(cfg_.num_games));
        for (int i = 0; i < cfg_.num_games; ++i) {
            auto& slot = slots_[i];
            slot.rng.seed(cfg_.seed + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
            slot.arena.reserve(static_cast<size_t>(cfg_.initial_arena_reserve));
            slot.arena_scratch.reserve(static_cast<size_t>(cfg_.initial_arena_reserve));
            slot.root_encoded_state.resize(static_cast<size_t>(codec::NUM_PLANES * 64));
            reset_slot_to_fen(slot, chess::constants::STARTPOS);
        }
    }

    void set_game_fen(int game_idx, const std::string& fen) {
        if (game_idx < 0 || game_idx >= cfg_.num_games) {
            throw std::out_of_range("game_idx out of range");
        }
        reset_slot_to_fen(slots_[game_idx], fen);
    }

    void reset_all_games(const std::string& fen = chess::constants::STARTPOS) {
        for (auto& slot : slots_) {
            reset_slot_to_fen(slot, fen);
        }
    }

    int select_batch(py::array_t<codec::InputScalar, py::array::c_style | py::array::forcecast> input_buf) {
        auto buf = input_buf.request();
        if (buf.ndim != 4 ||
            buf.shape[0] < cfg_.num_games ||
            buf.shape[1] != codec::NUM_PLANES ||
            buf.shape[2] != 8 ||
            buf.shape[3] != 8) {
            throw std::invalid_argument(
                "input_buf must have shape (>= num_games, NUM_PLANES, 8, 8)");
        }
        codec::InputScalar* out_ptr = static_cast<codec::InputScalar*>(buf.ptr);
        const std::size_t plane_stride = static_cast<std::size_t>(codec::NUM_PLANES * 64);

        std::atomic<int> batch_counter{0};
        const int G = cfg_.num_games;

        {
            py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 1)
            for (int g = 0; g < G; ++g) {
                select_for_slot(slots_[g], out_ptr, plane_stride, batch_counter);
            }
        }

        return batch_counter.load(std::memory_order_relaxed);
    }

    void expand_and_backup_batch(
        int batch_size,
        py::array_t<float, py::array::c_style | py::array::forcecast> policy_buf,
        py::array_t<float, py::array::c_style | py::array::forcecast> value_buf) {
        if (batch_size <= 0) {
            return;
        }
        auto p_buf = policy_buf.request();
        auto v_buf = value_buf.request();
        if (p_buf.ndim != 2 || p_buf.shape[0] < batch_size || p_buf.shape[1] != codec::ACTION_SIZE) {
            throw std::invalid_argument("policy_buf must have shape (>= batch_size, ACTION_SIZE)");
        }
        if (v_buf.ndim != 1 || v_buf.shape[0] < batch_size) {
            throw std::invalid_argument("value_buf must have shape (>= batch_size,)");
        }

        const float* policies = static_cast<const float*>(p_buf.ptr);
        const float* values = static_cast<const float*>(v_buf.ptr);
        const int G = cfg_.num_games;

        {
            py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic, 1)
            for (int g = 0; g < G; ++g) {
                GameSlot& slot = slots_[g];
                if (!slot.pending_eval) {
                    continue;
                }
                const int bidx = slot.pending_batch_idx;
                const float* raw_logits = policies + static_cast<std::size_t>(bidx) * codec::ACTION_SIZE;
                const float raw_val = std::clamp(values[bidx], -1.0f, 1.0f);

                expand_and_backup_slot(slot, raw_logits, raw_val);
                slot.pending_eval = false;
                slot.pending_batch_idx = -1;
                slot.stats.total_nn_evals += 1;

                if (slot.move_initialized &&
                    static_cast<int>(slot.arena[0].visits) >= slot.target_visits) {
                    commit_move(slot);
                }
            }
        }
    }

    py::dict pop_completed_samples() {
        std::vector<CompletedSample> all;
        for (auto& slot : slots_) {
            if (!slot.completed_queue.empty()) {
                all.insert(all.end(),
                           std::make_move_iterator(slot.completed_queue.begin()),
                           std::make_move_iterator(slot.completed_queue.end()));
                slot.completed_queue.clear();
            }
        }

        const py::ssize_t n = static_cast<py::ssize_t>(all.size());
        const py::ssize_t state_elems = static_cast<py::ssize_t>(codec::NUM_PLANES * 64);

        py::array_t<codec::InputScalar> states(
            std::vector<py::ssize_t>{n, codec::NUM_PLANES, 8, 8});
        py::array_t<float> outcome_z(n);
        py::array_t<uint8_t> wdl_target(n);
        py::array_t<uint8_t> has_next_pi(n);
        py::array_t<int64_t> pi_indptr(n + 1);
        py::array_t<int64_t> next_pi_indptr(n + 1);

        int64_t total_pi_nnz = 0;
        int64_t total_next_pi_nnz = 0;
        for (const auto& s : all) {
            total_pi_nnz += static_cast<int64_t>(s.pi_indices.size());
            total_next_pi_nnz += static_cast<int64_t>(s.next_pi_indices.size());
        }

        py::array_t<int32_t> pi_indices(total_pi_nnz);
        py::array_t<float> pi_probs(total_pi_nnz);
        py::array_t<int32_t> next_pi_indices(total_next_pi_nnz);
        py::array_t<float> next_pi_probs(total_next_pi_nnz);

        auto* st_ptr = states.mutable_data();
        auto* z_ptr = outcome_z.mutable_data();
        auto* wdl_ptr = wdl_target.mutable_data();
        auto* hnp_ptr = has_next_pi.mutable_data();
        auto* p_ptr = pi_indptr.mutable_data();
        auto* np_ptr = next_pi_indptr.mutable_data();
        auto* pi_idx_ptr = pi_indices.mutable_data();
        auto* pi_prb_ptr = pi_probs.mutable_data();
        auto* npi_idx_ptr = next_pi_indices.mutable_data();
        auto* npi_prb_ptr = next_pi_probs.mutable_data();

        p_ptr[0] = 0;
        np_ptr[0] = 0;
        int64_t p_off = 0;
        int64_t np_off = 0;

        for (py::ssize_t i = 0; i < n; ++i) {
            const auto& s = all[i];
            std::memcpy(st_ptr + i * state_elems,
                        s.state.data(),
                        static_cast<std::size_t>(state_elems) * sizeof(codec::InputScalar));
            z_ptr[i] = s.outcome_z;
            wdl_ptr[i] = s.wdl_target;
            hnp_ptr[i] = s.has_next_pi;

            const int64_t k = static_cast<int64_t>(s.pi_indices.size());
            if (k > 0) {
                std::memcpy(pi_idx_ptr + p_off, s.pi_indices.data(), static_cast<std::size_t>(k) * sizeof(int32_t));
                std::memcpy(pi_prb_ptr + p_off, s.pi_probs.data(), static_cast<std::size_t>(k) * sizeof(float));
            }
            p_off += k;
            p_ptr[i + 1] = p_off;

            const int64_t nk = static_cast<int64_t>(s.next_pi_indices.size());
            if (nk > 0) {
                std::memcpy(npi_idx_ptr + np_off, s.next_pi_indices.data(), static_cast<std::size_t>(nk) * sizeof(int32_t));
                std::memcpy(npi_prb_ptr + np_off, s.next_pi_probs.data(), static_cast<std::size_t>(nk) * sizeof(float));
            }
            np_off += nk;
            np_ptr[i + 1] = np_off;
        }

        py::dict out;
        out["count"] = n;
        out["states"] = std::move(states);
        out["outcome_z"] = std::move(outcome_z);
        out["wdl_target"] = std::move(wdl_target);
        out["has_next_pi"] = std::move(has_next_pi);
        out["pi_indptr"] = std::move(pi_indptr);
        out["pi_indices"] = std::move(pi_indices);
        out["pi_probs"] = std::move(pi_probs);
        out["next_pi_indptr"] = std::move(next_pi_indptr);
        out["next_pi_indices"] = std::move(next_pi_indices);
        out["next_pi_probs"] = std::move(next_pi_probs);
        return out;
    }

    py::dict get_stats() const {
        EngineStats agg;
        for (const auto& s : slots_) {
            agg.total_games_finished += s.stats.total_games_finished;
            agg.total_moves_played += s.stats.total_moves_played;
            agg.total_nn_evals += s.stats.total_nn_evals;
            agg.total_full_searches += s.stats.total_full_searches;
            agg.total_fast_searches += s.stats.total_fast_searches;
            agg.white_wins += s.stats.white_wins;
            agg.black_wins += s.stats.black_wins;
            agg.draws += s.stats.draws;
        }
        py::dict d;
        d["total_games_finished"] = agg.total_games_finished;
        d["total_moves_played"] = agg.total_moves_played;
        d["total_nn_evals"] = agg.total_nn_evals;
        d["total_full_searches"] = agg.total_full_searches;
        d["total_fast_searches"] = agg.total_fast_searches;
        d["white_wins"] = agg.white_wins;
        d["black_wins"] = agg.black_wins;
        d["draws"] = agg.draws;
        return d;
    }

    std::vector<size_t> get_arena_sizes() const {
        std::vector<size_t> out;
        out.reserve(slots_.size());
        for (const auto& s : slots_) {
            out.push_back(s.arena.size());
        }
        return out;
    }

    std::vector<size_t> get_arena_capacities() const {
        std::vector<size_t> out;
        out.reserve(slots_.size());
        for (const auto& s : slots_) {
            out.push_back(s.arena.capacity());
        }
        return out;
    }

    // Expose single-game diagnostic inspection for tests
    py::dict get_game_root_info(int game_idx) const {
        if (game_idx < 0 || game_idx >= cfg_.num_games) {
            throw std::out_of_range("game_idx out of range");
        }
        const auto& slot = slots_[game_idx];
        py::dict d;
        d["fen"] = slot.root_board.getFen();
        d["game_ply"] = slot.game_ply;
        d["arena_size"] = slot.arena.size();
        d["move_initialized"] = slot.move_initialized;
        d["is_full_search"] = slot.is_full_search;
        d["target_visits"] = slot.target_visits;
        if (!slot.arena.empty()) {
            const auto& r = slot.arena[0];
            d["root_visits"] = r.visits;
            d["root_q"] = (r.visits > 0) ? (r.value_sum / static_cast<float>(r.visits)) : 0.0f;
            d["root_nn_value"] = r.nn_value;
            d["root_num_children"] = r.num_children;
            py::list child_visits;
            py::list child_priors;
            py::list child_q_parent;
            py::list child_actions;
            for (int i = 0; i < r.num_children; ++i) {
                const auto& c = slot.arena[r.first_child + i];
                child_visits.append(c.visits);
                child_priors.append(c.prior);
                child_q_parent.append((c.visits > 0) ? -(c.value_sum / static_cast<float>(c.visits)) : 0.0f);
                child_actions.append(c.action_id);
            }
            d["child_visits"] = child_visits;
            d["child_priors"] = child_priors;
            d["child_q_parent"] = child_q_parent;
            d["child_actions"] = child_actions;
        }
        return d;
    }

    int num_games() const noexcept { return cfg_.num_games; }

private:
    EngineConfig cfg_;
    std::vector<GameSlot> slots_;

    void reset_slot_to_fen(GameSlot& slot, const std::string& fen) {
        slot.root_board = chess::Board::fromFen(fen);
        slot.hash_history.clear();
        slot.hash_history.push_back(slot.root_board.hash());
        slot.move_history.clear();
        slot.game_ply = 0;

        slot.arena.clear();
        if (static_cast<int>(slot.arena.capacity()) > cfg_.max_arena_shrink_cap) {
            std::vector<MCTSNode> fresh;
            fresh.reserve(static_cast<size_t>(cfg_.initial_arena_reserve));
            slot.arena.swap(fresh);
            std::vector<MCTSNode> fresh_scratch;
            fresh_scratch.reserve(static_cast<size_t>(cfg_.initial_arena_reserve));
            slot.arena_scratch.swap(fresh_scratch);
        }
        slot.arena.resize(1);
        slot.arena[0] = MCTSNode{};

        slot.move_initialized = false;
        slot.is_full_search = false;
        slot.target_visits = 0;
        slot.dirichlet_applied = false;
        slot.pending_eval = false;
        slot.pending_batch_idx = -1;
        slot.pending_leaf_idx = -1;
        slot.pending_path.clear();
        slot.game_samples.clear();
    }

    void finish_game(GameSlot& slot, float white_outcome) {
        // white_outcome: +1.0 = White win, 0.0 = Draw, -1.0 = Black win
        slot.stats.total_games_finished += 1;
        if (white_outcome > 0.5f) {
            slot.stats.white_wins += 1;
        } else if (white_outcome < -0.5f) {
            slot.stats.black_wins += 1;
        } else {
            slot.stats.draws += 1;
        }

        const size_t m = slot.game_samples.size();
        for (size_t i = 0; i < m; ++i) {
            auto& rec = slot.game_samples[i];
            CompletedSample comp;
            comp.state = std::move(rec.state);
            comp.pi_indices = std::move(rec.pi_indices);
            comp.pi_probs = std::move(rec.pi_probs);

            const float z = rec.stm_white ? white_outcome : -white_outcome;
            comp.outcome_z = z;
            if (z > 0.5f) {
                comp.wdl_target = 2;
            } else if (z < -0.5f) {
                comp.wdl_target = 0;
            } else {
                comp.wdl_target = 1;
            }

            if (i + 1 < m && slot.game_samples[i + 1].ply == rec.ply + 1) {
                comp.has_next_pi = 1;
                comp.next_pi_indices = slot.game_samples[i + 1].pi_indices;
                comp.next_pi_probs = slot.game_samples[i + 1].pi_probs;
            } else {
                comp.has_next_pi = 0;
            }

            slot.completed_queue.push_back(std::move(comp));
        }

        reset_slot_to_fen(slot, chess::constants::STARTPOS);
    }

    void apply_dirichlet_noise(GameSlot& slot) {
        MCTSNode& root = slot.arena[0];
        const int nc = root.num_children;
        if (nc <= 1 || slot.dirichlet_applied) {
            slot.dirichlet_applied = true;
            return;
        }
        const float alpha = (cfg_.dirichlet_alpha > 0.0f)
                                ? cfg_.dirichlet_alpha
                                : (10.0f / static_cast<float>(nc));
        std::gamma_distribution<float> gamma(alpha, 1.0f);
        std::vector<float> noise(static_cast<size_t>(nc));
        float sum = 0.0f;
        for (int i = 0; i < nc; ++i) {
            const float g = std::max(1e-7f, gamma(slot.rng));
            noise[i] = g;
            sum += g;
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(nc));
        const float eps = cfg_.dirichlet_eps;
        for (int i = 0; i < nc; ++i) {
            MCTSNode& child = slot.arena[root.first_child + i];
            child.prior = (1.0f - eps) * child.prior + eps * (noise[i] * inv_sum);
        }
        slot.dirichlet_applied = true;
    }

    bool init_move_search(GameSlot& slot) {
        // Check if root_board is terminal or max_game_plies reached
        chess::Movelist legal;
        const int root_rep = count_hash_occurrences(slot.hash_history, {}, slot.root_board.hash());
        const auto [is_term, term_val_stm] = evaluate_terminal(slot.root_board, root_rep, legal);
        if (is_term) {
            const float white_out = (slot.root_board.sideToMove() == chess::Color::WHITE)
                                        ? term_val_stm
                                        : -term_val_stm;
            finish_game(slot, white_out);
            return false;
        }
        if (slot.game_ply >= cfg_.max_game_plies) {
            finish_game(slot, 0.0f);
            return false;
        }

        // Roll Playout Cap Randomization (PCR)
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        slot.is_full_search = (u01(slot.rng) < cfg_.p_full);
        const int existing_visits = static_cast<int>(slot.arena[0].visits);
        if (slot.is_full_search) {
            slot.target_visits = std::max(cfg_.n_full, existing_visits + cfg_.n_full / 2);
            slot.stats.total_full_searches += 1;
        } else {
            slot.target_visits = (existing_visits < cfg_.n_fast) ? cfg_.n_fast : (existing_visits + 1);
            slot.stats.total_fast_searches += 1;
        }
        slot.dirichlet_applied = false;
        slot.move_initialized = true;

        // Snapshot canonical encoded state at root for training sample if Full Search
        if (slot.is_full_search) {
            const codec::BoardHistory bh = build_board_history(slot.move_history, {}, root_rep);
            codec::encode_board_into(slot.root_board, bh, slot.root_encoded_state.data(), &legal);
        }

        // If root is already expanded from tree reuse and this is Full Search, apply Dirichlet now
        if (slot.is_full_search && slot.arena[0].is_expanded()) {
            apply_dirichlet_noise(slot);
        }

        return true;
    }

    int32_t select_child_puct(const GameSlot& slot, int32_t node_idx) const noexcept {
        const MCTSNode& parent = slot.arena[node_idx];
        const int nc = parent.num_children;
        const int32_t first = parent.first_child;
        const bool is_root = (node_idx == 0);
        const float sum_N = static_cast<float>(std::max<uint32_t>(1, parent.visits));

        // Forced Playouts at root during Full Search
        if (is_root && slot.is_full_search && cfg_.enable_forced_playouts) {
            int32_t forced_idx = -1;
            float best_deficit = 0.0f;
            for (int i = 0; i < nc; ++i) {
                const MCTSNode& c = slot.arena[first + i];
                if (c.visits >= 1) {
                    const float n_forced = std::sqrt(cfg_.forced_playout_k * c.prior * sum_N);
                    const float deficit = n_forced - static_cast<float>(c.visits);
                    if (deficit > best_deficit) {
                        best_deficit = deficit;
                        forced_idx = first + i;
                    }
                }
            }
            if (forced_idx >= 0) {
                return forced_idx;
            }
        }

        const float sqrt_N = std::sqrt(sum_N);
        const float fpu_red = is_root ? cfg_.root_fpu_reduction : cfg_.fpu_reduction;
        const float fpu_val = parent.nn_value - fpu_red;

        int32_t best_idx = first;
        float best_score = -std::numeric_limits<float>::infinity();

        for (int i = 0; i < nc; ++i) {
            const MCTSNode& c = slot.arena[first + i];
            const float q = (c.visits > 0) ? -(c.value_sum / static_cast<float>(c.visits)) : fpu_val;
            const float u = cfg_.c_puct * c.prior * sqrt_N / (1.0f + static_cast<float>(c.visits));
            const float score = q + u;
            if (score > best_score) {
                best_score = score;
                best_idx = first + i;
            }
        }
        return best_idx;
    }

    void backup_path(GameSlot& slot, const std::vector<int32_t>& path, float leaf_value) noexcept {
        // leaf_value is from the perspective of path.back()'s side-to-move.
        float v = leaf_value;
        for (int i = static_cast<int>(path.size()) - 1; i >= 0; --i) {
            MCTSNode& node = slot.arena[path[i]];
            node.visits += 1;
            node.value_sum += v;
            v = -v;
        }
    }

    void select_for_slot(GameSlot& slot,
                         codec::InputScalar* out_ptr,
                         std::size_t plane_stride,
                         std::atomic<int>& batch_counter) {
        std::vector<int32_t> path;
        std::vector<uint64_t> path_hashes;
        std::vector<chess::Move> path_moves;
        path.reserve(64);
        path_hashes.reserve(64);
        path_moves.reserve(64);
        chess::Movelist legal;

        // Bound purely-CPU terminal iterations to avoid pathological infinite loops
        for (int cpu_iter = 0; cpu_iter < 4096; ++cpu_iter) {
            if (!slot.move_initialized) {
                if (!init_move_search(slot)) {
                    continue;  // game ended and reset
                }
            }

            if (slot.arena[0].is_expanded() &&
                static_cast<int>(slot.arena[0].visits) >= slot.target_visits) {
                commit_move(slot);
                continue;
            }

            // Descend from root (arena[0])
            path.clear();
            path_hashes.clear();
            path_moves.clear();
            chess::Board sim_board = slot.root_board;
            int32_t cur_idx = 0;
            path.push_back(0);

            while (slot.arena[cur_idx].is_expanded() &&
                   !slot.arena[cur_idx].is_terminal() &&
                   slot.arena[cur_idx].num_children > 0) {
                const int32_t child_idx = select_child_puct(slot, cur_idx);
                const chess::Move mv(slot.arena[child_idx].move_raw);
                sim_board.makeMove(mv);
                path_moves.push_back(mv);
                path_hashes.push_back(sim_board.hash());
                path.push_back(child_idx);
                cur_idx = child_idx;
            }

            const MCTSNode& leaf = slot.arena[cur_idx];
            if (leaf.is_terminal()) {
                backup_path(slot, path, static_cast<float>(leaf.terminal_result));
                if (static_cast<int>(slot.arena[0].visits) >= slot.target_visits) {
                    commit_move(slot);
                }
                continue;
            }

            // Unexpanded leaf: check terminal status on CPU first
            const int rep_count = count_hash_occurrences(
                slot.hash_history, path_hashes, sim_board.hash());
            const auto [is_term, term_val] = evaluate_terminal(sim_board, rep_count, legal);
            if (is_term) {
                MCTSNode& mut_leaf = slot.arena[cur_idx];
                mut_leaf.flags |= FLAG_TERMINAL | FLAG_EXPANDED;
                mut_leaf.terminal_result = static_cast<int8_t>(std::lround(term_val));
                mut_leaf.nn_value = term_val;
                backup_path(slot, path, term_val);
                if (static_cast<int>(slot.arena[0].visits) >= slot.target_visits) {
                    commit_move(slot);
                }
                continue;
            }

            // Non-terminal leaf -> enqueue for GPU evaluation
            const int bidx = batch_counter.fetch_add(1, std::memory_order_relaxed);
            const codec::BoardHistory bh = build_board_history(
                slot.move_history, path_moves, rep_count);
            codec::encode_board_into(
                sim_board, bh, out_ptr + static_cast<std::size_t>(bidx) * plane_stride, &legal);

            slot.pending_eval = true;
            slot.pending_batch_idx = bidx;
            slot.pending_leaf_idx = cur_idx;
            slot.pending_path = std::move(path);
            slot.pending_board = sim_board;
            return;
        }
    }

    void expand_and_backup_slot(GameSlot& slot, const float* raw_logits, float raw_val) {
        const int32_t leaf_idx = slot.pending_leaf_idx;
        const chess::Board& board = slot.pending_board;
        const chess::Color turn = board.sideToMove();

        chess::Movelist legal;
        chess::movegen::legalmoves(legal, board);

        const int nc = static_cast<int>(legal.size());
        if (nc == 0) {
            const float term_val = board.inCheck() ? -1.0f : 0.0f;
            MCTSNode& leaf = slot.arena[leaf_idx];
            leaf.flags |= FLAG_TERMINAL | FLAG_EXPANDED;
            leaf.terminal_result = static_cast<int8_t>(std::lround(term_val));
            leaf.nn_value = term_val;
            backup_path(slot, slot.pending_path, term_val);
            return;
        }

        // Masked softmax ONLY over legal actions
        std::array<int, 256> action_ids{};
        std::array<float, 256> priors{};
        float max_logit = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < nc; ++i) {
            const int aid = codec::encode_move(legal[i], turn);
            action_ids[i] = aid;
            const float logit = raw_logits[aid];
            priors[i] = logit;
            if (logit > max_logit) {
                max_logit = logit;
            }
        }
        float exp_sum = 0.0f;
        for (int i = 0; i < nc; ++i) {
            const float e = std::exp(priors[i] - max_logit);
            priors[i] = e;
            exp_sum += e;
        }
        const float inv_exp = (exp_sum > 0.0f) ? (1.0f / exp_sum) : (1.0f / static_cast<float>(nc));
        for (int i = 0; i < nc; ++i) {
            priors[i] *= inv_exp;
        }

        // Resize arena BEFORE taking any node references!
        const int32_t first_child = static_cast<int32_t>(slot.arena.size());
        slot.arena.resize(static_cast<size_t>(first_child + nc));

        MCTSNode& leaf = slot.arena[leaf_idx];
        leaf.first_child = first_child;
        leaf.num_children = static_cast<uint16_t>(nc);
        leaf.nn_value = raw_val;
        leaf.flags |= FLAG_EXPANDED;

        for (int i = 0; i < nc; ++i) {
            MCTSNode& child = slot.arena[first_child + i];
            child = MCTSNode{};
            child.parent_idx = leaf_idx;
            child.move_raw = legal[i].move();
            child.action_id = action_ids[i];
            child.prior = priors[i];
        }

        if (leaf_idx == 0 && slot.is_full_search) {
            apply_dirichlet_noise(slot);
        }

        backup_path(slot, slot.pending_path, raw_val);
    }

    void compact_subtree(GameSlot& slot, int32_t new_root_old_idx) {
        slot.arena_scratch.clear();
        // BFS compaction keeps siblings contiguous, matching flat arena invariant
        slot.arena_scratch.push_back(slot.arena[new_root_old_idx]);
        slot.arena_scratch[0].parent_idx = -1;

        size_t q_idx = 0;
        while (q_idx < slot.arena_scratch.size()) {
            const int32_t old_first = slot.arena_scratch[q_idx].first_child;
            const uint16_t nc = slot.arena_scratch[q_idx].num_children;
            if (nc > 0 && old_first >= 0) {
                const int32_t new_first = static_cast<int32_t>(slot.arena_scratch.size());
                slot.arena_scratch[q_idx].first_child = new_first;
                for (uint16_t i = 0; i < nc; ++i) {
                    MCTSNode c = slot.arena[old_first + i];
                    c.parent_idx = static_cast<int32_t>(q_idx);
                    slot.arena_scratch.push_back(c);
                }
            } else {
                slot.arena_scratch[q_idx].first_child = -1;
            }
            ++q_idx;
        }

        slot.arena.swap(slot.arena_scratch);
        slot.arena_scratch.clear();
    }

    void commit_move(GameSlot& slot) {
        const MCTSNode& root = slot.arena[0];
        const int nc = root.num_children;
        if (nc <= 0 || root.first_child < 0) {
            slot.move_initialized = false;
            return;
        }
        const int32_t first = root.first_child;

        // Identify best child by visit count (tie-break by prior)
        int best_i = 0;
        uint32_t best_visits = slot.arena[first].visits;
        for (int i = 1; i < nc; ++i) {
            const auto& c = slot.arena[first + i];
            if (c.visits > best_visits ||
                (c.visits == best_visits && c.prior > slot.arena[first + best_i].prior)) {
                best_visits = c.visits;
                best_i = i;
            }
        }

        // Compute pruned visit counts (Policy Target Pruning for Full Search)
        std::vector<float> target_counts(static_cast<size_t>(nc), 0.0f);
        if (slot.is_full_search && cfg_.enable_policy_pruning && cfg_.enable_forced_playouts) {
            const float sum_N = static_cast<float>(std::max<uint32_t>(1, root.visits));
            const float sqrt_N = std::sqrt(sum_N);
            const auto& bc = slot.arena[first + best_i];
            const float best_q = (bc.visits > 0) ? -(bc.value_sum / static_cast<float>(bc.visits)) : root.nn_value;
            const float best_puct = best_q + cfg_.c_puct * bc.prior * sqrt_N / (1.0f + static_cast<float>(bc.visits));

            for (int i = 0; i < nc; ++i) {
                const auto& c = slot.arena[first + i];
                if (i == best_i) {
                    target_counts[i] = static_cast<float>(c.visits);
                    continue;
                }
                if (c.visits == 0) {
                    target_counts[i] = 0.0f;
                    continue;
                }
                const float q_c = -(c.value_sum / static_cast<float>(c.visits));
                const float max_sub = std::floor(std::sqrt(cfg_.forced_playout_k * c.prior * sum_N));
                int new_n = static_cast<int>(c.visits);
                if (best_puct > q_c + 1e-6f) {
                    const float n_thresh = (cfg_.c_puct * c.prior * sqrt_N) / (best_puct - q_c) - 1.0f;
                    const int n_min = std::max(0, static_cast<int>(c.visits) - static_cast<int>(max_sub));
                    const int n_target = static_cast<int>(std::ceil(n_thresh));
                    new_n = std::clamp(n_target, n_min, static_cast<int>(c.visits));
                }
                // Prune non-best children left with <= 1 visit
                if (new_n <= 1) {
                    new_n = 0;
                }
                target_counts[i] = static_cast<float>(new_n);
            }
        } else {
            for (int i = 0; i < nc; ++i) {
                target_counts[i] = static_cast<float>(slot.arena[first + i].visits);
            }
        }

        // Record training sample ONLY for Full Search moves
        if (slot.is_full_search) {
            float sum_pi = 0.0f;
            for (float v : target_counts) {
                sum_pi += v;
            }
            if (sum_pi <= 0.0f) {
                target_counts[best_i] = 1.0f;
                sum_pi = 1.0f;
            }

            RecordedSample rec;
            rec.state = slot.root_encoded_state;
            rec.ply = slot.game_ply;
            rec.stm_white = (slot.root_board.sideToMove() == chess::Color::WHITE);
            for (int i = 0; i < nc; ++i) {
                if (target_counts[i] > 0.0f) {
                    rec.pi_indices.push_back(slot.arena[first + i].action_id);
                    rec.pi_probs.push_back(target_counts[i] / sum_pi);
                }
            }
            slot.game_samples.push_back(std::move(rec));
        }

        // Choose move: temperature sampling in opening, argmax afterwards
        int chosen_i = best_i;
        if (slot.game_ply < cfg_.temp_moves && cfg_.opening_temperature > 1e-4f) {
            const float inv_t = 1.0f / cfg_.opening_temperature;
            std::vector<double> weights(static_cast<size_t>(nc), 0.0);
            double w_sum = 0.0;
            for (int i = 0; i < nc; ++i) {
                const float cnt = static_cast<float>(slot.arena[first + i].visits);
                if (cnt > 0.0f) {
                    const double w = std::pow(static_cast<double>(cnt), static_cast<double>(inv_t));
                    weights[i] = w;
                    w_sum += w;
                }
            }
            if (w_sum > 0.0) {
                std::discrete_distribution<int> dist(weights.begin(), weights.end());
                chosen_i = dist(slot.rng);
            }
        }

        const int32_t chosen_child_idx = first + chosen_i;
        const chess::Move chosen_move(slot.arena[chosen_child_idx].move_raw);

        // Advance board + history
        slot.root_board.makeMove(chosen_move);
        slot.hash_history.push_back(slot.root_board.hash());
        slot.move_history.push_back(chosen_move);
        slot.game_ply += 1;
        slot.stats.total_moves_played += 1;

        // Tree reuse: compact chosen subtree to arena[0]
        compact_subtree(slot, chosen_child_idx);

        slot.move_initialized = false;
        slot.dirichlet_applied = false;
    }
};

}  // namespace mcts

// ============================================================================
// Diagnostic / Parity helper functions exposed to Python
// ============================================================================
static py::array_t<codec::InputScalar> encode_fen(
    const std::string& fen,
    const std::vector<std::string>& recent_uci_moves = {},
    int repetition_count = 1) {
    chess::Board board = chess::Board::fromFen(fen);
    codec::BoardHistory bh;
    bh.repetition_count = repetition_count;

    // Recent moves passed oldest->newest or we replay? Note: recent_uci_moves are
    // expected oldest->newest, up to HISTORY_LEN. Let's encode on a dummy board if needed,
    // or wait: to properly tag Move::CASTLING / Move::ENPASSANT for recent moves when
    // replaying from an earlier FEN, let's check uci::uciToMove on a temp board OR parse UCI.
    // Wait: if someone passes recent_uci_moves WITHOUT the prior board, we can still
    // construct normal moves or resolve castling from the standard square!
    // Even better: also expose encode_moves_from_fen(start_fen, uci_moves).
    const int n = static_cast<int>(recent_uci_moves.size());
    const int take = std::min(n, codec::HISTORY_LEN);
    for (int k = 0; k < take; ++k) {
        const std::string& uci = recent_uci_moves[static_cast<size_t>(n - 1 - k)];
        if (uci.size() >= 4) {
            const chess::Square f(uci.substr(0, 2));
            const chess::Square t(uci.substr(2, 2));
            bh.moves[k] = chess::Move::make<chess::Move::NORMAL>(f, t);
        }
    }
    bh.count = take;

    py::array_t<codec::InputScalar> arr(
        std::vector<py::ssize_t>{codec::NUM_PLANES, 8, 8});
    codec::encode_board_into(board, bh, arr.mutable_data(), nullptr);
    return arr;
}

static py::array_t<codec::InputScalar> encode_fen_with_history(
    const std::string& start_fen,
    const std::vector<std::string>& uci_moves) {
    chess::Board board = chess::Board::fromFen(start_fen);
    std::vector<uint64_t> hashes;
    std::vector<chess::Move> moves;
    hashes.push_back(board.hash());
    for (const auto& u : uci_moves) {
        chess::Move m = chess::uci::uciToMove(board, u);
        if (m == chess::Move::NO_MOVE) {
            throw std::invalid_argument("Invalid UCI move in history: " + u);
        }
        board.makeMove(m);
        hashes.push_back(board.hash());
        moves.push_back(m);
    }
    const int rep = mcts::count_hash_occurrences(hashes, {}, board.hash());
    const codec::BoardHistory bh = mcts::build_board_history(moves, {}, rep);

    py::array_t<codec::InputScalar> arr(
        std::vector<py::ssize_t>{codec::NUM_PLANES, 8, 8});
    codec::encode_board_into(board, bh, arr.mutable_data(), nullptr);
    return arr;
}

static int encode_uci_move(const std::string& fen, const std::string& uci) {
    chess::Board board = chess::Board::fromFen(fen);
    chess::Move m = chess::uci::uciToMove(board, uci);
    if (m == chess::Move::NO_MOVE) {
        throw std::invalid_argument("Invalid UCI move: " + uci);
    }
    return codec::encode_move(m, board.sideToMove());
}

static std::string decode_action_to_uci(const std::string& fen, int action_id) {
    chess::Board board = chess::Board::fromFen(fen);
    chess::Move m = codec::decode_move(action_id, board);
    return chess::uci::moveToUci(m, board.chess960());
}

static std::vector<int> get_legal_action_ids(const std::string& fen) {
    chess::Board board = chess::Board::fromFen(fen);
    chess::Movelist legal;
    chess::movegen::legalmoves(legal, board);
    std::vector<int> ids;
    ids.reserve(legal.size());
    const auto turn = board.sideToMove();
    for (const auto& m : legal) {
        ids.push_back(codec::encode_move(m, turn));
    }
    return ids;
}

PYBIND11_MODULE(mcts_cpp, m) {
    m.doc() = "KataGo-style C++17 Bitboard & Flat-Arena MCTS Self-Play Engine";

    // Hot-swappable codec metadata getters
    m.def("get_num_planes", []() { return codec::NUM_PLANES; });
    m.def("get_action_size", []() { return codec::ACTION_SIZE; });
    m.def("get_history_len", []() { return codec::HISTORY_LEN; });
    m.def("get_input_dtype", []() { return std::string(codec::INPUT_DTYPE); });
    m.def("get_use_perspective_flip", []() { return codec::USE_PERSPECTIVE_FLIP; });

    // Diagnostic / Parity helpers
    m.def("encode_fen",
          &encode_fen,
          py::arg("fen"),
          py::arg("recent_uci_moves") = std::vector<std::string>{},
          py::arg("repetition_count") = 1);
    m.def("encode_fen_with_history",
          &encode_fen_with_history,
          py::arg("start_fen"),
          py::arg("uci_moves") = std::vector<std::string>{});
    m.def("encode_uci_move", &encode_uci_move, py::arg("fen"), py::arg("uci"));
    m.def("decode_action_to_uci", &decode_action_to_uci, py::arg("fen"), py::arg("action_id"));
    m.def("get_legal_action_ids", &get_legal_action_ids, py::arg("fen"));

    py::class_<mcts::EngineConfig>(m, "EngineConfig")
        .def(py::init<>())
        .def_readwrite("num_games", &mcts::EngineConfig::num_games)
        .def_readwrite("n_full", &mcts::EngineConfig::n_full)
        .def_readwrite("n_fast", &mcts::EngineConfig::n_fast)
        .def_readwrite("p_full", &mcts::EngineConfig::p_full)
        .def_readwrite("c_puct", &mcts::EngineConfig::c_puct)
        .def_readwrite("fpu_reduction", &mcts::EngineConfig::fpu_reduction)
        .def_readwrite("root_fpu_reduction", &mcts::EngineConfig::root_fpu_reduction)
        .def_readwrite("dirichlet_alpha", &mcts::EngineConfig::dirichlet_alpha)
        .def_readwrite("dirichlet_eps", &mcts::EngineConfig::dirichlet_eps)
        .def_readwrite("enable_forced_playouts", &mcts::EngineConfig::enable_forced_playouts)
        .def_readwrite("forced_playout_k", &mcts::EngineConfig::forced_playout_k)
        .def_readwrite("enable_policy_pruning", &mcts::EngineConfig::enable_policy_pruning)
        .def_readwrite("temp_moves", &mcts::EngineConfig::temp_moves)
        .def_readwrite("opening_temperature", &mcts::EngineConfig::opening_temperature)
        .def_readwrite("max_game_plies", &mcts::EngineConfig::max_game_plies)
        .def_readwrite("initial_arena_reserve", &mcts::EngineConfig::initial_arena_reserve)
        .def_readwrite("max_arena_shrink_cap", &mcts::EngineConfig::max_arena_shrink_cap)
        .def_readwrite("seed", &mcts::EngineConfig::seed);

    py::class_<mcts::SelfPlayEngine>(m, "SelfPlayEngine")
        .def(py::init<const mcts::EngineConfig&>(), py::arg("config"))
        .def("set_game_fen", &mcts::SelfPlayEngine::set_game_fen, py::arg("game_idx"), py::arg("fen"))
        .def("reset_all_games", &mcts::SelfPlayEngine::reset_all_games, py::arg("fen") = chess::constants::STARTPOS)
        .def("select_batch", &mcts::SelfPlayEngine::select_batch, py::arg("input_buf"))
        .def("expand_and_backup_batch",
             &mcts::SelfPlayEngine::expand_and_backup_batch,
             py::arg("batch_size"),
             py::arg("policy_buf"),
             py::arg("value_buf"))
        .def("pop_completed_samples", &mcts::SelfPlayEngine::pop_completed_samples)
        .def("get_stats", &mcts::SelfPlayEngine::get_stats)
        .def("get_arena_sizes", &mcts::SelfPlayEngine::get_arena_sizes)
        .def("get_arena_capacities", &mcts::SelfPlayEngine::get_arena_capacities)
        .def("get_game_root_info", &mcts::SelfPlayEngine::get_game_root_info, py::arg("game_idx"))
        .def_property_readonly("num_games", &mcts::SelfPlayEngine::num_games);
}
