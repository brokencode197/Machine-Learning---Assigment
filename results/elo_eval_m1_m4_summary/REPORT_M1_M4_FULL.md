# Báo Cáo Đánh Giá Toàn Diện 4 Mô Hình `M1–M4` (Offline, Elo, Tàn Cuộc Table 11, CPU/GPU & ONNX INT8)

> **Tóm tắt 30 giây:** Toàn bộ thí nghiệm đối chứng 2×2 trên **200.000 ván KingBase** (`lc0 112` vs `FX v2 51` × `Standard 3×3` vs `KRB 5×5`) đã hoàn tất với tổng cộng **1.252 ván đấu có kiểm chứng PGN** (432 ván `M1–M4 Policy`, 280 ván `M1–M4 MCTS-32`, và 540 ván `M4-10k vs M4-200k` Policy & MCTS-64), hiệu chuẩn trên thang **Stockfish 19 `UCI_Elo` (CCRL Blitz)** kèm thống kê **Pentanomial 95% CI, LOS** và **Bradley-Terry MLE**.

![Tổng quan thí nghiệm đối chứng 2x2 M1-M4](m1_m4_complete_overview.png)

---

## 1. Bảng Tổng Hợp 4 Mô Hình `M1–M4` (200k ván KingBase)

| Model | Biểu diễn | Kernel | Params | FLOPs (Lý thuyết / Thực thi) | Policy Top-1 | Policy Top-5 | WDL Acc | Value MSE | OCB Thắng (Table 11) | Policy Elo (432 ván) | MCTS-32 Elo (280 ván) | GPU `bs=64` (`pos/s`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M1`** | `lc0` (112) | `3×3` | 1.06M | 113.3M / 113.3M | 49.03% | 87.71% | 50.01% | 0.5260 | 40% (2/5) | 1490.6 ± 49.6 | 1418.8 ± 72.1 | 3,554 |
| **`M2`** | `v2` (51) | `3×3` | 1.01M | 106.6M / 106.6M | 48.80% | 87.45% | 51.49% | 0.5072 | **100% (5/5)** | 1455.8 ± 50.2 | 1402.2 ± 67.2 | **3,616** |
| **`M3`** | `lc0` (112) | `KRB 5×5` | 1.06M | 113.3M / 120.4M | **50.46%** | **89.01%** | 50.67% | 0.5177 | 20% (1/5) | **1600.8 ± 50.2** | **1535.5 ± 68.4** | 3,036 |
| **`M4`** | `v2` (51) | `KRB 5×5` | 1.01M | 106.6M / 113.7M | 50.34% | 88.83% | **51.77%** | **0.5026** | **100% (5/5)** | **1600.8 ± 49.7** | **1535.5 ± 59.5** | 3,026 |

> **Kết quả M4 ở MCTS-64 (`results/elo_eval/`, 540 ván):** Khi tăng lên 64 mô phỏng/nước (`MCTS-64 + WDLP`), **`M4-200k` đạt `1644.2 ± 55.6 Elo`** (thắng `Stockfish-1500` **66.7%, LOS 97.3%**, ngang ngửa `Stockfish-1700` **48.3%**; mạnh hơn bản train 10k ván `M4-10k` tới **+445 Elo**).

---

## 2. Bốn Phát Hiện Khoa Học Nổi Bật (Khớp Lý Thuyết Cả 2 Bài Báo)

### 2.1. Nhân tích chập `KRB 5×5` (Paper 2 — Mathiot et al., ICGA) mang lại mức tăng Elo rất lớn và có ý nghĩa thống kê
- **Ở chế độ Policy (0-search, 432 ván):**
  - `M3 (lc0/KRB)` vượt `M1 (lc0/3×3)` **+110.2 Elo** (đối đầu trực tiếp thắng `13–8–3` = **70.8%, LOS 99.2%**).
  - `M4 (v2/KRB)` vượt `M2 (v2/3×3)` **+145.0 Elo** (đối đầu trực tiếp thắng `10–12–2` = **66.7%, LOS 99.5%**).
- **Ở chế độ MCTS-32 (280 ván):**
  - `M4 (MCTS-32)` **bất bại ở vòng Round-Robin nội bộ**: thắng `M1` **70.0%** (`+147 Elo, LOS 99.7%`), thắng `M2` **72.5%** (`+168 Elo, LOS 99.8%`), và nhỉnh hơn `M3` **52.5%** (`+17 Elo`).
- **Chi phí tốc độ:** Trên PyTorch (chưa có kernel CUDA rời cho 9 tọa độ KRB), `KRB 5×5` thực thi dense `5×5` nên chậm hơn `Standard 3×3` khoảng **~16–19.5%** trên GPU (`3,026` vs `3,616 pos/s`), nhưng đổi lại tăng tới **+110–145 Elo** và **+1.5% Policy Top-1** với **cùng số tham số**.

### 2.2. Biểu diễn đặc trưng `FX v2` (Paper 1 — Czech et al., 2024) cải thiện vượt trội nhánh Value/WDLP & Tàn cuộc
- **Trên tập test 814k thế cờ:** Giảm từ `112` xuống `51` mặt phẳng (nhẹ hơn **54% băng thông input**) nhưng `M2/M4` vẫn tăng **WDL Accuracy thêm +1.1% đến +1.5%** và giảm **Value MSE rõ rệt** (`0.5260 → 0.5072` và `0.5177 → 0.5026`).
- **Trên 20 thế tàn cuộc Tượng khác màu (Paper 1 — Table 11):**
  - Cả hai mô hình `lc0` (`M1`, `M3`) chỉ nhận đúng dấu thắng **40% (2/5)** và **20% (1/5)**.
  - Cả hai mô hình `FX v2` (`M2`, `M4`) đạt **100% (5/5)** dấu thắng và `Mean |v| wins` cao hơn hẳn (`0.587 / 0.566` vs `0.491 / 0.454`), chứng minh trực tiếp các mặt phẳng vật chất/chiếu/đặc trưng của FX giúp mạng đánh giá tàn cuộc chính xác hơn.

### 2.3. Ảnh hưởng của Virtual-Loss Batching trong MCTS-32 vs MCTS-64
- Ở `MCTS-64` (`leaf_batch_size=16`, 4 lượt cập nhật cây/nước), `M4-200k` đạt **`1644.2 ± 55.6 Elo`** (tăng **+106 Elo** so với Policy).
- Ở `MCTS-32` với cùng `leaf_batch_size=16`, cây chỉ kịp cập nhật **2 batch lớn** nên nhiễu *virtual loss* làm Elo tuyệt đối (`1535.5`) thấp hơn `MCTS-64`, dù thứ hạng tương đối giữa 4 mô hình vẫn nhất quán tuyệt đối (`M4 ≈ M3 >> M1 ≈ M2`). Khuyến nghị luôn đặt tỷ lệ `simulations / leaf_batch_size ≥ 4` (ví dụ `sims=64, batch=16` hoặc `sims=32, batch=4–8`).

### 2.4. Hiệu năng Phần cứng (CPU vs GPU) & Lượng tử hóa Deploy (ONNX INT8)
- **PyTorch FP32/FP16 trên GTX 1050 vs CPU i5-7300HQ (`M4-200k`):**
  - Thông lượng cực đại (`bs=256`): **GPU FP16 `3,286 pos/s`** (`59.6 MB` VRAM) — nhanh hơn CPU 4T (`223 pos/s`) tới **14.7×**.
  - Thực chiến `MCTS-64`: **GPU `421.8 nodes/s` (152 ms/nước)** vs **CPU `54.6 nodes/s` (1,172 ms/nước)** → GPU nhanh hơn **7.7×**.
- **ONNX Runtime INT8 cho Deploy CPU (`hf_space/checkpoints/`):**
  - `m4_int8_hybrid.onnx` (**2.00 MB**, nén **6.3×**): chạy CPU chỉ **0.97 ms/thế cờ (`1,034 pos/s`)**, giữ **90.8%** đồng thuận nước đi với FP32 → **lựa chọn tốt nhất cho bản demo web**.
  - `m1_int8_full.onnx` (**1.29 MB**, nén **10×**): nhanh nhất CPU (**0.57 ms**, `1,761 pos/s`), nhưng Top-1 giảm ~2.6% (`47.8% → 45.2%`).

---

## 3. Biểu Đồ Chi Tiết & Kho Kết Quả Kiểm Chứng

### 3.1. Giải đấu `M1–M4` Policy (432 ván, Stockfish 1320 / 1500 / 1700)
![Elo M1-M4 Policy](policy_elo_ratings.png)
![Ma trận M1-M4 Policy](policy_matchup_matrix.png)
![Table 11 OCB M1-M4](policy_ocb_endgame_comparison.png)

### 3.2. Giải đấu `M1–M4` MCTS-32 + WDLP (280 ván, Stockfish 1500 / 1700)
![Elo M1-M4 MCTS-32](mcts32_elo_ratings.png)
![Ma trận M1-M4 MCTS-32](mcts32_matchup_matrix.png)

### 3.3. Đường dẫn đầy đủ các bộ kết quả
- **M1–M4 Policy (432 ván + PGN):** `results/elo_eval_m1_m4_policy/REPORT_ELO.md` & `games.pgn`
- **M1–M4 MCTS-32 (280 ván + PGN):** `results/elo_eval_m1_m4_mcts/REPORT_ELO.md` & `games.pgn`
- **M4-10k vs M4-200k Policy & MCTS-64 (540 ván + PGN):** `results/elo_eval/REPORT_ELO.md` & `games.pgn`
- **Benchmark CPU vs GPU & M1–M4 Hardware:** `results/benchmark_full/REPORT_BENCHMARK.md`
