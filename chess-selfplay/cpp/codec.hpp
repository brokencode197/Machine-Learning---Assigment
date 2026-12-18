#pragma once

/**
 * [HOT-SWAPPABLE BOUNDARY]
 * Default implementation matches `src/chessnet/encoding/` (V2: 51 float32 planes,
 * 4672 AlphaZero policy actions, 8-ply move history, canonical perspective flip).
 *
 * To plug in a different model/encoding later, ONLY edit this file (`codec.hpp`)
 * and `python/model_adapter.py` without touching `mcts_engine.cpp` or `train.py`.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "third_party/chess.hpp"

namespace codec {

// ============================================================================
// Hot-swappable tensor & action space metadata (queried dynamically by Python)
// ============================================================================
using InputScalar = float;
inline constexpr const char* INPUT_DTYPE = "float32";
inline constexpr int NUM_PLANES = 51;
inline constexpr int ACTION_SIZE = 4672;
inline constexpr int HISTORY_LEN = 8;
inline constexpr bool USE_PERSPECTIVE_FLIP = true;

inline constexpr int NUM_SQUARES = 64;
inline constexpr int NUM_MOVE_PLANES = 73;

// Reference maxima matching src/chessnet/encoding/planes.py (V2.0)
inline constexpr float NO_PROGRESS_MAX = 100.0f;
inline constexpr std::array<float, 5> MATERIAL_MAX = {8.0f, 3.0f, 3.0f, 3.0f, 2.0f};

// 8 compass directions (dr, df): N, NE, E, SE, S, SW, W, NW
inline constexpr std::array<std::pair<int, int>, 8> QUEEN_DIRS = {{
    {1, 0},
    {1, 1},
    {0, 1},
    {-1, 1},
    {-1, 0},
    {-1, -1},
    {0, -1},
    {1, -1},
}};

// 8 knight offsets (dr, df) matching policy_map.py
inline constexpr std::array<std::pair<int, int>, 8> KNIGHT_DELTAS = {{
    {2, 1},
    {1, 2},
    {-1, 2},
    {-2, 1},
    {-2, -1},
    {-1, -2},
    {1, -2},
    {2, -1},
}};

struct BoardHistory {
    std::array<chess::Move, HISTORY_LEN> moves{};  // index 0 = oldest in window, or we use recent_moves[0] = most recent
    int count = 0;  // number of valid recent moves stored in recent_moves[0..count-1] (0 = most recent)
    int repetition_count = 1;  // 1 = first occurrence, 2 = occurred >=2 times, 3 = >=3 times
};

// Orient square index [0..63] to P1 (side-to-move) canonical perspective.
[[nodiscard]] inline int orient_square(int sq, chess::Color turn) noexcept {
    if constexpr (!USE_PERSPECTIVE_FLIP) {
        return sq;
    }
    return (turn == chess::Color::WHITE) ? sq : (sq ^ 56);
}

// Vertically flip a 64-bit bitboard if Black is to move.
[[nodiscard]] inline std::uint64_t orient_bitboard(std::uint64_t bb, chess::Color turn) noexcept {
    if constexpr (!USE_PERSPECTIVE_FLIP) {
        return bb;
    }
    if (turn == chess::Color::WHITE) {
        return bb;
    }
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(bb);
#else
    return ((bb & 0x00000000000000FFULL) << 56) |
           ((bb & 0x000000000000FF00ULL) << 40) |
           ((bb & 0x0000000000FF0000ULL) << 24) |
           ((bb & 0x00000000FF000000ULL) << 8) |
           ((bb & 0x000000FF00000000ULL) >> 8) |
           ((bb & 0x0000FF0000000000ULL) >> 24) |
           ((bb & 0x00FF000000000000ULL) >> 40) |
           ((bb & 0xFF00000000000000ULL) >> 56);
#endif
}

// disservin/chess-library stores castling as king-captures-rook (e1h1, e1a1, e8h8, e8a8).
// Convert Move::CASTLING target squares to standard king destinations (g1, c1, g8, c8)
// so both encode_move() and the 16 last-move planes match python-chess 1-to-1.
inline void standard_move_squares(chess::Move m, int& from_sq, int& to_sq) noexcept {
    from_sq = m.from().index();
    to_sq = m.to().index();
    if (m.typeOf() == chess::Move::CASTLING) {
        const int rank_base = from_sq & 56;
        to_sq = (to_sq > from_sq) ? (rank_base + 6) : (rank_base + 2);
    }
}

[[nodiscard]] inline int encode_move(chess::Move move, chess::Color turn) noexcept {
    int raw_from = 0;
    int raw_to = 0;
    standard_move_squares(move, raw_from, raw_to);

    const int from_sq = orient_square(raw_from, turn);
    const int to_sq = orient_square(raw_to, turn);

    const int from_rank = from_sq >> 3;
    const int from_file = from_sq & 7;
    const int to_rank = to_sq >> 3;
    const int to_file = to_sq & 7;
    const int dr = to_rank - from_rank;
    const int df = to_file - from_file;

    int plane = 0;
    if (move.typeOf() == chess::Move::PROMOTION &&
        move.promotionType() != chess::PieceType::QUEEN) {
        const int dir_idx = df + 1;  // -1 -> 0 (left), 0 -> 1 (straight), +1 -> 2 (right)
        int piece_idx = 0;
        const auto pt = move.promotionType();
        if (pt == chess::PieceType::KNIGHT) {
            piece_idx = 0;
        } else if (pt == chess::PieceType::BISHOP) {
            piece_idx = 1;
        } else if (pt == chess::PieceType::ROOK) {
            piece_idx = 2;
        }
        plane = 64 + dir_idx * 3 + piece_idx;
    } else {
        // Check knight offsets first
        int knight_idx = -1;
        for (int i = 0; i < 8; ++i) {
            if (KNIGHT_DELTAS[i].first == dr && KNIGHT_DELTAS[i].second == df) {
                knight_idx = i;
                break;
            }
        }
        if (knight_idx >= 0) {
            plane = 56 + knight_idx;
        } else {
            const int dist = std::max(std::abs(dr), std::abs(df));
            const int sr = (dr == 0) ? 0 : (dr > 0 ? 1 : -1);
            const int sf = (df == 0) ? 0 : (df > 0 ? 1 : -1);
            int dir_idx = 0;
            for (int i = 0; i < 8; ++i) {
                if (QUEEN_DIRS[i].first == sr && QUEEN_DIRS[i].second == sf) {
                    dir_idx = i;
                    break;
                }
            }
            plane = dir_idx * 7 + (dist - 1);
        }
    }

    return from_sq * NUM_MOVE_PLANES + plane;
}

[[nodiscard]] inline chess::Move decode_move(int action_id, const chess::Board& board) {
    if (action_id < 0 || action_id >= ACTION_SIZE) {
        throw std::out_of_range("action_id out of range [0, 4672)");
    }
    const chess::Color turn = board.sideToMove();
    const int from_sq = action_id / NUM_MOVE_PLANES;
    const int plane = action_id % NUM_MOVE_PLANES;
    const int from_rank = from_sq >> 3;
    const int from_file = from_sq & 7;

    int dr = 0;
    int df = 0;
    bool is_underpromo = false;
    chess::PieceType promo_pt = chess::PieceType::NONE;

    if (plane >= 64) {
        const int sub = plane - 64;
        df = (sub / 3) - 1;
        dr = 1;
        is_underpromo = true;
        const int p = sub % 3;
        promo_pt = (p == 0) ? chess::PieceType::KNIGHT
                            : (p == 1 ? chess::PieceType::BISHOP : chess::PieceType::ROOK);
    } else if (plane >= 56) {
        dr = KNIGHT_DELTAS[plane - 56].first;
        df = KNIGHT_DELTAS[plane - 56].second;
    } else {
        const int dir_idx = plane / 7;
        const int dist = (plane % 7) + 1;
        dr = QUEEN_DIRS[dir_idx].first * dist;
        df = QUEEN_DIRS[dir_idx].second * dist;
    }

    const int to_rank = from_rank + dr;
    const int to_file = from_file + df;
    if (to_rank < 0 || to_rank >= 8 || to_file < 0 || to_file >= 8) {
        throw std::invalid_argument("Decoded off-board target square");
    }

    const int to_sq = (to_rank << 3) | to_file;
    const chess::Square real_from(orient_square(from_sq, turn));
    const chess::Square real_to(orient_square(to_sq, turn));

    const auto moving_piece = board.at(real_from);
    if (is_underpromo) {
        return chess::Move::make<chess::Move::PROMOTION>(real_from, real_to, promo_pt);
    }

    if (moving_piece.type() == chess::PieceType::PAWN) {
        if (to_rank == 7) {
            return chess::Move::make<chess::Move::PROMOTION>(
                real_from, real_to, chess::PieceType::QUEEN);
        }
        if (real_to == board.enpassantSq()) {
            return chess::Move::make<chess::Move::ENPASSANT>(real_from, real_to);
        }
    }

    if (moving_piece.type() == chess::PieceType::KING &&
        !board.chess960() &&
        chess::Square::distance(real_from, real_to) == 2) {
        const chess::Square rook_sq(
            real_to > real_from ? chess::File::FILE_H : chess::File::FILE_A,
            real_from.rank());
        return chess::Move::make<chess::Move::CASTLING>(real_from, rook_sq);
    }

    return chess::Move::make<chess::Move::NORMAL>(real_from, real_to);
}

inline void fill_constant_plane(float* dst, float val) noexcept {
    std::fill(dst, dst + 64, val);
}

inline void write_bitboard_plane(float* dst, std::uint64_t bb) noexcept {
    for (int sq = 0; sq < 64; ++sq) {
        dst[sq] = ((bb >> sq) & 1ULL) ? 1.0f : 0.0f;
    }
}

[[nodiscard]] inline bool has_legal_ep(const chess::Board& board,
                                       const chess::Movelist* legal_moves_opt) noexcept {
    if (board.enpassantSq() == chess::Square::NO_SQ) {
        return false;
    }
    if (legal_moves_opt != nullptr) {
        for (const auto& m : *legal_moves_opt) {
            if (m.typeOf() == chess::Move::ENPASSANT) {
                return true;
            }
        }
        return false;
    }
    chess::Movelist moves;
    chess::movegen::legalmoves(moves, board);
    for (const auto& m : moves) {
        if (m.typeOf() == chess::Move::ENPASSANT) {
            return true;
        }
    }
    return false;
}

[[nodiscard]] inline bool has_opposite_color_bishops(const chess::Board& board) noexcept {
    const auto wb = board.pieces(chess::PieceType::BISHOP, chess::Color::WHITE);
    const auto bb = board.pieces(chess::PieceType::BISHOP, chess::Color::BLACK);
    if (wb.count() != 1 || bb.count() != 1) {
        return false;
    }
    return !chess::Square::same_color(wb.lsb(), bb.lsb());
}

/**
 * Encode `board` + `history` into `out` buffer of shape (NUM_PLANES, 8, 8) = 51 * 64 floats.
 * Matches `src/chessnet/encoding/planes.py` (version="v2") bit-for-bit.
 */
inline void encode_board_into(const chess::Board& board,
                              const BoardHistory& history,
                              InputScalar* out,
                              const chess::Movelist* legal_moves_opt = nullptr) noexcept {
    std::memset(out, 0, static_cast<std::size_t>(NUM_PLANES * 64) * sizeof(InputScalar));

    const chess::Color p1 = board.sideToMove();
    const chess::Color p2 = ~p1;

    static constexpr std::array<chess::PieceType::underlying, 6> PIECE_ORDER = {{
        chess::PieceType::PAWN,
        chess::PieceType::KNIGHT,
        chess::PieceType::BISHOP,
        chess::PieceType::ROOK,
        chess::PieceType::QUEEN,
        chess::PieceType::KING,
    }};

    std::array<int, 5> p1_counts{};
    std::array<int, 5> p2_counts{};
    std::uint64_t p1_mask_bb = 0ULL;
    std::uint64_t p2_mask_bb = 0ULL;

    // Planes 0..5: P1 pieces; Planes 6..11: P2 pieces
    for (int i = 0; i < 6; ++i) {
        const auto pt = chess::PieceType(PIECE_ORDER[i]);
        const auto bb1_raw = board.pieces(pt, p1);
        const auto bb2_raw = board.pieces(pt, p2);
        const std::uint64_t bb1 = orient_bitboard(bb1_raw.getBits(), p1);
        const std::uint64_t bb2 = orient_bitboard(bb2_raw.getBits(), p1);
        p1_mask_bb |= bb1;
        p2_mask_bb |= bb2;
        write_bitboard_plane(out + i * 64, bb1);
        write_bitboard_plane(out + (6 + i) * 64, bb2);
        if (i < 5) {
            p1_counts[i] = bb1_raw.count();
            p2_counts[i] = bb2_raw.count();
        }
    }

    // Planes 12..13: repetition flags
    fill_constant_plane(out + 12 * 64, history.repetition_count >= 2 ? 1.0f : 0.0f);
    fill_constant_plane(out + 13 * 64, history.repetition_count >= 3 ? 1.0f : 0.0f);

    // Plane 14: en-passant square (only when a legal EP capture exists)
    if (has_legal_ep(board, legal_moves_opt)) {
        const int ep_sq = orient_square(board.enpassantSq().index(), p1);
        out[14 * 64 + ep_sq] = 1.0f;
    }

    // Planes 15..18: castling rights
    const auto cr = board.castlingRights();
    using Side = chess::Board::CastlingRights::Side;
    fill_constant_plane(out + 15 * 64, cr.has(p1, Side::KING_SIDE) ? 1.0f : 0.0f);
    fill_constant_plane(out + 16 * 64, cr.has(p1, Side::QUEEN_SIDE) ? 1.0f : 0.0f);
    fill_constant_plane(out + 17 * 64, cr.has(p2, Side::KING_SIDE) ? 1.0f : 0.0f);
    fill_constant_plane(out + 18 * 64, cr.has(p2, Side::QUEEN_SIDE) ? 1.0f : 0.0f);

    // Plane 19: no_progress_count scaled to [-1, 1]
    const float no_prog = std::clamp(
        (static_cast<float>(board.halfMoveClock()) / (NO_PROGRESS_MAX * 0.5f)) - 1.0f,
        -1.0f,
        1.0f);
    fill_constant_plane(out + 19 * 64, no_prog);

    // Planes 20..35: last 8 moves (origin, target), most recent first (history.moves[0..count-1])
    const int num_hist = std::min(HISTORY_LEN, history.count);
    for (int k = 0; k < num_hist; ++k) {
        const chess::Move mv = history.moves[k];
        if (mv == chess::Move::NO_MOVE) {
            continue;
        }
        int raw_from = 0;
        int raw_to = 0;
        standard_move_squares(mv, raw_from, raw_to);
        const int o_sq = orient_square(raw_from, p1);
        const int t_sq = orient_square(raw_to, p1);
        out[(20 + 2 * k) * 64 + o_sq] = 1.0f;
        out[(20 + 2 * k + 1) * 64 + t_sq] = 1.0f;
    }

    // Planes 36..37: P1 & P2 piece masks
    write_bitboard_plane(out + 36 * 64, p1_mask_bb);
    write_bitboard_plane(out + 37 * 64, p2_mask_bb);

    // Plane 38: canonical checkerboard ((rank + file) % 2 == 1)
    float* cb = out + 38 * 64;
    for (int r = 0; r < 8; ++r) {
        for (int f = 0; f < 8; ++f) {
            cb[r * 8 + f] = ((r + f) & 1) ? 1.0f : 0.0f;
        }
    }

    // Planes 39..43: material difference (P1 - P2) scaled to [-1, 1]
    for (int i = 0; i < 5; ++i) {
        const float diff = static_cast<float>(p1_counts[i] - p2_counts[i]);
        const float scaled = std::clamp(diff / MATERIAL_MAX[i], -1.0f, 1.0f);
        fill_constant_plane(out + (39 + i) * 64, scaled);
    }

    // Plane 44: opposite color bishops
    fill_constant_plane(out + 44 * 64, has_opposite_color_bishops(board) ? 1.0f : 0.0f);

    // Plane 45: checkers (opponent pieces giving check to P1 king)
    const std::uint64_t checkers_bb = orient_bitboard(board.checkers().getBits(), p1);
    write_bitboard_plane(out + 45 * 64, checkers_bb);

    // Planes 46..50: P1 material counts scaled to [-1, 1]
    for (int i = 0; i < 5; ++i) {
        const float cnt = static_cast<float>(p1_counts[i]);
        const float scaled = std::clamp(2.0f * (cnt / MATERIAL_MAX[i]) - 1.0f, -1.0f, 1.0f);
        fill_constant_plane(out + (46 + i) * 64, scaled);
    }
}

}  // namespace codec
