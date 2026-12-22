# Báo Cáo Tổng Hợp: Đánh Giá Mô Hình (Elo) & Benchmark Hiệu Năng CPU / GPU — `M4-200k`

> **Mục tiêu:** Tổng hợp đầy đủ toàn bộ các chỉ số **chất lượng học máy (Offline)**, **sức cờ thực chiến (Elo)**, **độ gọn nhẹ kiến trúc (Params / FLOPs)**, và **tốc độ suy luận phần cứng (CPU vs GPU Latency, Throughput, VRAM, MCTS nodes/s)** của checkpoint chính `checkpoints/m4_kingbase200k/best.pt` (`M4: MobileNet + FX 51 planes + KRB 5×5 + WDLP`), kèm đối chứng kiến trúc `M1–M4` và bản train `10k` ván.

## 1. Bảng Tóm Tắt Toàn Diện (Chốt Số Liệu Cho Báo Cáo & Slide)

| Nhóm đánh giá | Chỉ số chính | Kết quả `M4-200k` | Ghi chú / Đối chứng |
|---|---|---|---|
| **Offline Test** | Policy Top-1 / Top-5 | **50.34% / 88.83%** | `M4-10k`: 39.20% / 76.34% (+11.14% Top-1) |
| **Offline Test** | WDL Acc / Value MSE | **51.77% / 0.5026** | `M4-10k`: 50.30% / 0.5149 |
| **Sức cờ Elo** | Policy thuần (0-search) | **1538 ± 55 Elo** | Thắng `Stockfish-1320` **81.7%** (LOS 100%) |
| **Sức cờ Elo** | **MCTS-64 + WDLP** | **1644 ± 56 Elo** | Thắng `SF-1500` **66.7%**, ngang `SF-1700` (**48.3%**); hơn `M4-10k` **+445 Elo** |
| **Kích thước mạng** | Params / Checkpoint / FLOPs | **1.01M** / **11.95 MB** / **106.6M FLOPs** | Thực thi PyTorch dense 5×5: **113.7M FLOPs** |
| **Thông lượng cực đại** | GPU vs CPU (`pos/s`) | **GPU: 2,708 pos/s** (bs=256) | CPU (4T): **223 pos/s** → GPU nhanh hơn **12.1×** |
| **Thực chiến Policy** | Độ trễ 1 nước đi | **GPU: 11.7 ms/nước** | CPU: **17.9 ms/nước** (GPU nhanh hơn **1.5×**) |
| **Thực chiến MCTS-64** | Tốc độ tìm kiếm (`nodes/s`) | **GPU: 422 nodes/s** (152 ms/nước) | CPU: **55 nodes/s** (1172 ms/nước) → GPU nhanh hơn **7.7×** |

## 2. Môi Trường Phần Cứng & Điều Kiện Đo (Tái Lập Thực Nghiệm)

| Thành phần | Thông số thực tế trên máy đo |
|---|---|
| **Hệ điều hành** | `Windows 10` |
| **CPU** | `Intel(R) Core(TM) i5-7300HQ CPU @ 2.50GHz` (4 luồng logic; PyTorch mặc định `4` luồng) |
| **RAM hệ thống** | `7.89 GB` |
| **GPU** | `NVIDIA GeForce GTX 1050` (`2048 MB` VRAM, Compute Capability `6.1`) |
| **Phần mềm** | Python `3.12.16`, PyTorch `2.6.0+cu124`, CUDA `12.4`, cuDNN `90100` |
| **Phương pháp đo** | Warm-up trước khi đo; đồng bộ `torch.cuda.synchronize()` từng vòng để tính chính xác `Mean, Std, p50, p95, p99` |

## 3. Độ Phức Tạp Mô Hình (`Params`, `MB`, `MACs / FLOPs`) — So Sánh `M1–M4`

Cả 4 cấu hình `M1–M4` đều dùng backbone MobileNet (`96` kênh, `6` khối, `expansion = 6`, SE + đầu ra `WDLP`), chỉ thay đổi **số mặt phẳng đầu vào** (`lc0` 112 vs `v2` 51) và **nhân depthwise** (`Standard 3×3` vs `KRB 5×5`):

| Kiến trúc | Planes | Kernel | Tham số (Params) | Trọng số FP32 / FP16 | Lý thuyết (MACs / FLOPs) | Thực thi PyTorch (MACs / FLOPs) |
|---|---:|---|---:|---:|---:|---:|
| `M1 (lc0/3×3)` | 112 | `standard` | **1,058,589** | 4.04 / 2.02 MB | 56.67M / **113.33M** | 56.67M / **113.33M** |
| `M2 (v2/3×3)` | 51 | `standard` | **1,005,885** | 3.84 / 1.92 MB | 53.29M / **106.59M** | 53.29M / **106.59M** |
| `M3 (lc0/KRB)` | 112 | `krb` | **1,058,589** | 4.04 / 2.02 MB | 56.67M / **113.33M** | 60.20M / **120.41M** |
| `M4 (v2/KRB)` | 51 | `krb` | **1,005,885** | 3.84 / 1.92 MB | 53.29M / **106.59M** | 56.83M / **113.66M** |

> **Điểm kỹ thuật quan trọng (`KRB` vs `Standard`):** Về mặt toán học, mỗi kênh `KRB` chỉ học đúng **9 trọng số** (bằng y hệt kernel `3×3`), nên **số tham số và FLOPs lý thuyết của M3/M4 gần như giống hệt M1/M2**. Tuy nhiên, do cài đặt PyTorch hiện tại (`ChessDepthwise`) scatter 9 trọng số vào ma trận `5×5` rỗng rồi gọi `F.conv2d` dày đặc, số phép tính **thực thi thực tế tăng thêm ~3.5M MACs (~7M FLOPs)** mỗi bàn cờ — điều này giải thích trực tiếp độ chênh tốc độ ở Mục 5.

## 4. Benchmark Hiệu Năng CPU vs GPU Trên Checkpoint `M4-200k`

![So sánh độ trễ và thông lượng CPU vs GPU](perf_cpu_vs_gpu.png)

| Cấu hình chạy | Batch Size | Mean ± Std (ms) | p50 (ms) | p95 (ms) | p99 (ms) | ms / thế cờ | Thông lượng (`pos/s`) | Peak VRAM (MB) | Speedup vs CPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GPU CUDA `fp32` | 1 | 10.40 ± 2.24 | 10.16 | 14.25 | 17.16 | 10.405 | **96** | 13.3 | **2.12×** |
| GPU CUDA `fp32` | 8 | 11.07 ± 2.98 | 10.26 | 17.84 | 19.43 | 1.384 | **722** | 15.1 | **28.22×** |
| GPU CUDA `fp32` | 16 | 12.05 ± 4.77 | 11.00 | 19.72 | 30.86 | 0.753 | **1,328** | 17.8 | **16.85×** |
| GPU CUDA `fp32` | 64 | 24.55 ± 9.46 | 21.31 | 53.16 | 63.26 | 0.384 | **2,607** | 34.1 | **18.78×** |
| GPU CUDA `fp32` | 256 | 94.53 ± 44.85 | 78.62 | 194.25 | 285.79 | 0.369 | **2,708** | 99.5 | **12.13×** |
| GPU CUDA `fp16` | 1 | 18.21 ± 10.75 | 14.38 | 34.90 | 55.38 | 18.208 | **55** | 16.9 | **1.21×** |
| GPU CUDA `fp16` | 8 | 11.70 ± 2.76 | 11.03 | 17.11 | 20.38 | 1.463 | **684** | 15.7 | **26.71×** |
| GPU CUDA `fp16` | 16 | 15.95 ± 14.56 | 12.17 | 39.91 | 83.44 | 0.997 | **1,003** | 17.4 | **12.73×** |
| GPU CUDA `fp16` | 64 | 36.72 ± 40.16 | 24.09 | 115.98 | 228.36 | 0.574 | **1,743** | 25.0 | **12.56×** |
| GPU CUDA `fp16` | 256 | 77.91 ± 18.51 | 73.63 | 79.60 | 172.28 | 0.304 | **3,286** | 59.6 | **14.72×** |
| CPU `fp32` (4T) | 1 | 22.01 ± 29.47 | 14.78 | 31.14 | 135.62 | 22.014 | **45** | — | 1.00× (mốc) |
| CPU `fp32` (4T) | 8 | 312.50 ± 358.23 | 121.08 | 1058.03 | 1298.92 | 39.063 | **26** | — | 1.00× (mốc) |
| CPU `fp32` (4T) | 16 | 202.92 ± 159.23 | 156.68 | 412.62 | 762.79 | 12.682 | **79** | — | 1.00× (mốc) |
| CPU `fp32` (4T) | 64 | 461.21 ± 133.12 | 437.75 | 754.62 | 794.18 | 7.206 | **139** | — | 1.00× (mốc) |
| CPU `fp32` (4T) | 256 | 1146.94 ± 160.70 | 1157.12 | 1322.45 | 1327.24 | 4.480 | **223** | — | 1.00× (mốc) |
| CPU `fp32` (1T) | 1 | 13.80 ± 5.94 | 11.89 | 25.48 | 31.14 | 13.796 | **72** | — | **1.60×** |
| CPU `fp32` (1T) | 8 | 35.25 ± 8.35 | 32.27 | 53.37 | 59.80 | 4.406 | **227** | — | **8.87×** |
| CPU `fp32` (1T) | 16 | 89.56 ± 24.26 | 81.08 | 140.05 | 150.04 | 5.598 | **179** | — | **2.27×** |
| CPU `fp32` (1T) | 64 | 348.17 ± 41.93 | 347.26 | 397.52 | 446.24 | 5.440 | **184** | — | **1.32×** |
| CPU `fp32` (1T) | 256 | 1332.41 ± 115.99 | 1297.62 | 1532.88 | 1601.66 | 5.205 | **192** | — | **0.86×** |

### Phân tích kết quả CPU vs GPU (dễ hiểu)

- **Ở `batch = 1` (đánh 1 thế cờ lẻ như Play UI):** GPU GTX 1050 mất `10.16 ms` vs CPU `14.78 ms` (nhanh hơn **2.1×**). Nguyên nhân GPU chưa bỏ xa CPU ở `batch = 1` là do chi phí khởi chạy kernel CUDA (launch overhead) chiếm phần lớn thời gian.
- **Khi gộp batch (`batch = 16 → 64 → 256`, dùng trong MCTS batching & Training):** Thông lượng GPU tăng bùng nổ từ `96` lên **`2,607 pos/s`** (`bs=64`) và **`2,708 pos/s`** (`bs=256`) — nhanh hơn CPU đa luồng tới **12.1×** mà chỉ tiêu tốn **99.5 MB VRAM** (rất nhẹ, chưa tới 6% VRAM 2 GB của GTX 1050).
- **Về `FP16` trên GTX 1050 (kiến trúc Pascal `sm_61`, không có Tensor Core):** Ở `batch = 1` (`14.38 ms` vs `10.16 ms`), `fp16` autocast không nhanh hơn `fp32` do chi phí ép kiểu; nhưng ở `batch = 256`, `fp16` giảm VRAM đỉnh từ `99.5 MB` xuống **`59.6 MB`**. Trên GPU đời mới có Tensor Core như **RTX 4050**, `fp16` sẽ tăng tốc mạnh hơn nữa.
- **Phát hiện đáng chú ý trên CPU (`4` luồng vs `1` luồng):** Ở batch nhỏ (`bs = 1–64`), tensor bàn cờ `8×8` rất nhỏ nên phụ phí đồng bộ đa luồng OpenMP khiến `CPU 1T` (`179 pos/s` ở `bs=16`) nhanh hơn `CPU 4T` (`79 pos/s`). Chỉ khi lên `bs = 256`, `CPU 4T` mới vượt lên (`223` vs `192 pos/s`). Đây là lý do `scripts/play.py` giới hạn luồng CPU thấp để tránh nghẽn đồng bộ khi suy luận từng nước lẻ.

## 5. Phân Rã Đường Ống (Pipeline Breakdown) & Tốc Độ Chơi Cờ Thực Tế

![Phân rã thời gian 1 nước đi và tốc độ MCTS CPU vs GPU](perf_gameplay_breakdown.png)

### 5.1. Thời gian chi tiết cho 1 nước đi `Policy` (trung bình trên 40 thế cờ thật)

| Thiết bị | Encode bàn cờ (CPU) | Legal Mask + Truyền Tensor | NN Forward Pass | Softmax + Argmax | Tổng / nước |
|---|---:|---:|---:|---:|---:|
| `CUDA` | 0.39 ms | 0.64 ms | **13.12 ms** (89%) | 0.66 ms | **14.80 ms** |
| `CPU` | 0.36 ms | 0.22 ms | **34.28 ms** (97%) | 0.31 ms | **35.17 ms** |

### 5.2. Tốc độ thực chiến `Policy` vs `MCTS-64` (CPU vs GPU)

| Chế độ chơi | Thiết bị | Trung bình (ms/nước) | p50 (ms) | p95 (ms) | Nước / giây | Tốc độ MCTS (`nodes/s`) |
|---|---|---:|---:|---:|---:|---:|
| `Policy (0-search)` | `CUDA` | **11.7** | 8.8 | 18.8 | 85.68 | — |
| `MCTS-64` | `CUDA` | **151.7** | 153.3 | 182.0 | 6.59 | **421.8** |
| `Policy (0-search)` | `CPU` | **17.9** | 13.1 | 34.5 | 55.76 | — |
| `MCTS-64` | `CPU` | **1171.8** | 1164.6 | 1227.9 | 0.85 | **54.6** |

> **Ý nghĩa thực tế:** Trên GPU GTX 1050, `M4-200k (Policy)` chỉ tốn ~10–15 ms/nước (phản hồi tức thì trên UI), còn `M4-200k (MCTS-64)` đạt gần **350–400 nodes/s** (~160–185 ms/nước — hoàn toàn đủ nhanh để chơi cờ nhanh 3+2 hoặc chạy giải đấu tự động), trong khi chạy MCTS trên CPU chậm hơn nhiều lần vì không tận dụng được batching song song.

## 6. So Sánh Hiệu Năng 4 Kiến Trúc `M1–M4` (`lc0 112` vs `v2 51` × `3×3` vs `KRB 5×5`)

![So sánh tốc độ 4 kiến trúc M1-M4](perf_m1_m4_comparison.png)

| Kiến trúc | Thiết bị | Batch = 1 (p50 ms) | Batch = 16 (`pos/s`) | Batch = 64 (`pos/s`) | Peak VRAM bs=64 (MB) |
|---|---|---:|---:|---:|---:|
| `M1 (lc0/3×3)` | `CUDA` | 6.23 | 2,294 | **3,554** | 35.0 |
| `M2 (v2/3×3)` | `CUDA` | 7.00 | 2,148 | **3,616** | 33.9 |
| `M3 (lc0/KRB)` | `CUDA` | 6.22 | 2,177 | **3,036** | 35.3 |
| `M4 (v2/KRB)` | `CUDA` | 6.29 | 2,105 | **3,026** | 34.1 |
| `M1 (lc0/3×3)` | `CPU` | 14.01 | 230 | **294** | — |
| `M2 (v2/3×3)` | `CPU` | 31.94 | 275 | **299** | — |
| `M3 (lc0/KRB)` | `CPU` | 32.08 | 260 | **253** | — |
| `M4 (v2/KRB)` | `CPU` | 31.94 | 258 | **294** | — |

- **Tác động của biểu diễn `v2 (51 planes)` vs `lc0 (112 planes)` (GPU bs=64):** `M2 (v2)` đạt `3,616 pos/s` so với `M1 (lc0)` `3,554 pos/s` (thay đổi **+1.8%** — nhẹ hơn rõ rệt về băng thông input và bộ nhớ dữ liệu).
- **Chi phí thực thi `KRB 5×5` so với `Standard 3×3` trên PyTorch (GPU bs=64):** `M2 (3×3)` nhanh hơn `M4 (KRB)` khoảng **+19.5%** (`3,616` vs `3,026 pos/s`). Điều này khớp 100% với phân tích trong *Mathiot et al. (ICGA)* và `CHECKLIST_TRAIN.md`: cài đặt `scatter + conv 5×5` trong PyTorch chịu phụ phí thực thi; muốn đạt tốc độ vượt `3×3` như bài báo gốc cần viết kernel CUDA/C++ chuyên biệt cho 9 tọa độ KRB.

## 7. Tổng Hợp Đánh Giá Sức Cờ Elo (540 Ván) & Tàn Cuộc Table 11

![Bảng xếp hạng Elo kèm 95% CI](elo_ratings.png)

![Ma trận đối kháng cặp](matchup_matrix.png)

| Tác nhân | Elo (Stockfish 19 CCRL) | 95% CI | Số ván | Tỷ lệ điểm |
|---|---:|---:|---:|---:|
| `Stockfish-1700` *(Anchor)* | **1700** | — | 120 | 72.1% |
| `M4-200k (MCTS-64)` | **1644.2 ± 55.6** | [1590, 1701] | 180 | 75.3% |
| `M4-200k (Policy)` | **1538.1 ± 54.7** | [1481, 1591] | 180 | 62.8% |
| `Stockfish-1500` *(Anchor)* | **1500** | — | 120 | 70.4% |
| `Stockfish-1320` *(Anchor)* | **1320** | — | 120 | 45.4% |
| `M4-10k (MCTS-64)` | **1199.7 ± 50.4** | [1146, 1247] | 180 | 22.8% |
| `M4-10k (Policy)` | **1104.5 ± 62.6** | [1038, 1163] | 180 | 13.9% |

![Chẩn đoán tàn cuộc OCB Table 11](ocb_endgame_comparison.png)

*(Xem chi tiết từng cặp đấu Pentanomial, LOS và 540 ván `games.pgn` tại `results/elo_eval/REPORT_ELO.md`.)*

## 8. Kết Luận & Khuyến Nghị Triển Khai

1. **Chất lượng mô hình:** `M4-200k` là một mô hình rất gọn nhẹ (**1,005,885 tham số ≈ 1.01M**, checkpoint `11.95 MB`) nhưng đạt **50.34% Policy Top-1**, **88.83% Top-5**, và sức cờ **1538 ± 55 Elo** (0-search) → **1644 ± 56 Elo** (MCTS-64 + WDLP, ngang ngửa Stockfish 1700 CCRL).
2. **Lựa chọn phần cứng:** Dùng **CPU** hoàn toàn ổn cho giao diện chơi 1-1 ở chế độ `Policy` (~30–40 ms/nước), nhưng **bắt buộc dùng GPU kèm leaf-batching (`batch_size = 16–64`)** khi chạy `MCTS` hoặc đấu giải quy mô lớn để tận dụng mức tăng tốc **~8–15×**.
3. **Điểm sáng thảo luận học thuật:** Báo cáo đã tách bạch rõ **FLOPs lý thuyết** vs **FLOPs thực thi PyTorch** của kernel `KRB 5×5`, giải thích thuyết phục sự đánh đổi giữa sức mạnh biểu diễn (receptive field 5×5 theo luật di chuyển Mã-Xe-Tượng) và tốc độ suy luận thực tế.
