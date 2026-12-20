# Báo Cáo Đánh Giá Sức Cờ (Elo) & Hiệu Năng Checkpoint ChessNet

> **Tóm tắt nhanh:** Báo cáo này đánh giá sức cờ thực tế của các checkpoint `ChessNet` bằng quy trình chuẩn học thuật kết hợp hai bài báo tham chiếu (*Czech et al., 2024* và *Mathiot et al., ICGA*) cùng tiêu chuẩn thống kê hiện đại của **Fishtest / Fastchess / Ordo**: **đấu đổi màu theo cặp khai cuộc ECO**, ước lượng **Pentanomial 95% CI + LOS**, **Bradley-Terry MLE neo bằng Stockfish 19 `UCI_Elo`**, kiểm tra **20 thế tàn cuộc Tượng khác màu (Table 11)**, và đo **độ trễ suy luận (Latency / Throughput)**.

## 1. Kết Quả Nổi Bật (Dễ Hiểu Trong 30 Giây)

- **Tác nhân mạnh nhất:** `M4-200k (MCTS-64)` đạt ước lượng **1644 ± 56 Elo** (khoảng tin cậy 95%: `[1590, 1701]`, thang đo **Stockfish 19 `UCI_Elo` / CCRL Blitz**).
- **Biên độ cải thiện tổng thể:** `M4-200k (MCTS-64)` mạnh hơn `M4-10k (Policy)` khoảng **+540 Elo** trên cùng bộ khai cuộc.
- **Quy mô thực nghiệm:** `540` ván đấu hoàn chỉnh (`15` khai cuộc ECO cổ điển × đổi màu Trắng/Đen mỗi cặp), lưu toàn bộ vào `games.pgn` để kiểm chứng độc lập bằng `Ordo` hoặc `BayesElo`.
- **Phần cứng & Cấu hình:** Thiết bị `cuda` (NVIDIA GeForce GTX 1050), MCTS PUCT `64` mô phỏng/nước (`c_puct = 1.5`), Stockfish `Stockfish 19` tại `movetime = 30 ms/nước`.

## 2. Phương Pháp Đánh Giá Chuẩn Học Thuật (5 Trụ Cột)

Tại sao **không** chỉ lấy `policy_accuracy` trên tập test để kết luận sức cờ?
Trong *Czech et al. (2024)* (Table 4–5), biểu diễn FX và đầu ra **WDLP** cải thiện mạnh **Value Loss** nhưng chỉ tăng rất nhẹ Policy Accuracy. Nếu chỉ đo Accuracy hoặc chỉ đánh `argmax(policy)` (0-search), nhánh Value/WDLP gần như **không được dùng đến**. Vì vậy, bộ đánh giá này gồm 5 trụ cột:

1. **Đấu đổi màu theo cặp khai cuộc (Paired-Opening ECO Suite):** Mỗi cặp đấu sử dụng `15` khai cuộc cân bằng trải dài từ `A00` đến `E99` (6–8 nửa nước). Mỗi khai cuộc được chơi **2 ván đảo màu** (A cầm Trắng vs B cầm Đen, sau đó B cầm Trắng vs A cầm Đen) để triệt tiêu lợi thế đi trước của quân Trắng và giảm một nửa phương sai.
2. **Thống kê Pentanomial & LOS (Chuẩn Fishtest / Fastchess):** Thay vì coi từng ván là độc lập (dễ đánh giá sai sai số), mỗi cặp đổi màu cho ra 1 trong 5 kết quả `(LL, LD, DD/WL, WD, WW)` với điểm cặp $X_i \in \{0, 0.25, 0.5, 0.75, 1\}$. Từ phân phối cặp tính ra $\Delta\text{Elo}$, khoảng tin cậy **95% CI** và **LOS** (*Likelihood of Superiority* — xác suất thực sự mạnh hơn).
3. **Hiệu chuẩn Elo đa neo bằng Bradley-Terry MLE (Chuẩn Ordo + Paper 2):** Kết hợp toàn bộ đồ thị trận đấu **Round-Robin nội bộ** giữa các checkpoint với **Gauntlet đối kháng Stockfish 19** (`UCI_LimitStrength=True`, các mức `UCI_Elo` cố định). Bộ giải **Bradley-Terry Maximum Likelihood** ước lượng đồng thời điểm Elo của tất cả các mô hình trên cùng thang đo CCRL, kèm **Pair-Cluster Bootstrap 95% CI** (lấy mẫu lại `2,000` lần ở cấp cặp khai cuộc).
4. **Ablation Tìm Kiếm (`Policy-only` vs `MCTS PUCT + WDLP`):** Đánh giá từng checkpoint ở **hai chế độ**: (a) `Policy` (0 tìm kiếm, `argmax` xác suất nước đi hợp lệ) và (b) `MCTS` (AlphaZero PUCT dùng xác suất Policy làm prior và `scalar_value(WDLP) = P(Win) - P(Loss)` làm giá trị nút lá), qua đó lượng hóa trực tiếp giá trị của nhánh Value/WDLP.
5. **Chẩn đoán Tàn cuộc Table 11 (Paper 1) & Đo Latency (`CHECKLIST_TRAIN.md`):** Kiểm tra 20 thế cờ tàn cuộc Tượng khác màu (*Opposite-Colored Bishops*, Table 11 trang 17 bài `2304.14918v2.pdf`) và đo thời gian suy luận đã warm-up (`ms/batch`, `positions/s`, peak VRAM) trên cả CUDA và CPU.

## 3. Bảng Xếp Hạng Elo Tổng Hợp

![Bảng xếp hạng Elo kèm khoảng tin cậy 95%](elo_ratings.png)

| Hạng | Tác nhân (Agent) | Loại | Elo (Thang Stockfish CCRL) | 95% CI | Elo Tương đối (vs yếu nhất) | Số ván | Tỷ lệ điểm |
|---:|---|---|---:|---:|---:|---:|---:|
| Anchor | `Stockfish-1700` | Mốc chuẩn Stockfish 19 | **1700** (cố định) | — | +488 | 120 | 72.1% |
| #1 | `M4-200k (MCTS-64)` | ChessNet | **1644.2 ± 55.6** | [1590, 1701] | +526.7 ± 83.3 | 180 | 75.3% |
| #2 | `M4-200k (Policy)` | ChessNet | **1538.1 ± 54.7** | [1481, 1591] | +424.9 ± 78.0 | 180 | 62.8% |
| Anchor | `Stockfish-1500` | Mốc chuẩn Stockfish 19 | **1500** (cố định) | — | +469 | 120 | 70.4% |
| Anchor | `Stockfish-1320` | Mốc chuẩn Stockfish 19 | **1320** (cố định) | — | +215 | 120 | 45.4% |
| #3 | `M4-10k (MCTS-64)` | ChessNet | **1199.7 ± 50.4** | [1146, 1247] | +93.7 ± 62.8 | 180 | 22.8% |
| #4 | `M4-10k (Policy)` | ChessNet | **1104.5 ± 62.6** | [1038, 1163] | +0.0 ± 0.0 | 180 | 13.9% |

> **Lưu ý thang đo:** Điểm Elo ở cột *Stockfish CCRL* được neo bằng các mốc `UCI_Elo` của Stockfish 19 (`Stockfish-1700`, `Stockfish-1500`, `Stockfish-1320`). Đây là thang đo tương đương **CCRL Blitz**, **không** đánh đồng trực tiếp với FIDE Elo ngoài đời thực.

## 4. Kết Quả Đối Kháng Chi Tiết (Pentanomial & LOS)

![Ma trận đối kháng cặp](matchup_matrix.png)

| Cặp đấu (A vs B) | Số ván (Cặp) | W - D - L (của A) | Điểm A (%) | Pentanomial (LL-LD-DD/WL-WD-WW) | ΔElo ± 95% CI | LOS |
|---|---:|---:|---:|---:|---:|---:|
| `M4-10k (Policy)` vs `M4-10k (MCTS-64)` | 30 (15) | 1-15-14 | 28.3% | `3-8-3-1-0` | **-161.2 ± 93.7** | 0.0% |
| `M4-10k (Policy)` vs `M4-200k (Policy)` | 30 (15) | 0-7-23 | 11.7% | `9-5-1-0-0` | **-351.7 ± 164.6** | 0.0% |
| `M4-10k (Policy)` vs `M4-200k (MCTS-64)` | 30 (15) | 1-3-26 | 8.3% | `11-3-1-0-0` | **-416.6 ± 312.5** | 0.0% |
| `M4-10k (MCTS-64)` vs `M4-200k (Policy)` | 30 (15) | 2-4-24 | 13.3% | `9-4-2-0-0` | **-325.2 ± 171.4** | 0.0% |
| `M4-10k (MCTS-64)` vs `M4-200k (MCTS-64)` | 30 (15) | 1-1-28 | 5.0% | `13-1-1-0-0` | **-511.5 ± 627.7** | 0.0% |
| `M4-200k (Policy)` vs `M4-200k (MCTS-64)` | 30 (15) | 5-15-10 | 41.7% | `2-4-7-1-1` | **-58.5 ± 97.3** | 10.9% |
| `M4-10k (Policy)` vs `Stockfish-1320` | 30 (15) | 2-5-23 | 15.0% | `9-4-1-1-0` | **-301.3 ± 200.0** | 0.0% |
| `M4-10k (Policy)` vs `Stockfish-1500` | 30 (15) | 1-4-25 | 10.0% | `10-4-1-0-0` | **-381.7 ± 206.4** | 0.0% |
| `M4-10k (Policy)` vs `Stockfish-1700` | 30 (15) | 0-6-24 | 10.0% | `10-4-1-0-0` | **-381.7 ± 206.4** | 0.0% |
| `M4-10k (MCTS-64)` vs `Stockfish-1320` | 30 (15) | 4-10-16 | 30.0% | `4-5-5-1-0` | **-147.2 ± 102.8** | 0.0% |
| `M4-10k (MCTS-64)` vs `Stockfish-1500` | 30 (15) | 0-2-28 | 3.3% | `13-2-0-0-0` | **-585.0 ± 585.3** | 0.0% |
| `M4-10k (MCTS-64)` vs `Stockfish-1700` | 30 (15) | 1-6-23 | 13.3% | `8-6-1-0-0` | **-325.2 ± 138.7** | 0.0% |
| `M4-200k (Policy)` vs `Stockfish-1320` | 30 (15) | 21-7-2 | 81.7% | `0-0-3-5-7` | **+259.5 ± 129.3** | 100.0% |
| `M4-200k (Policy)` vs `Stockfish-1500` | 30 (15) | 8-7-15 | 38.3% | `5-2-4-3-1` | **-82.6 ± 133.3** | 9.1% |
| `M4-200k (Policy)` vs `Stockfish-1700` | 30 (15) | 8-8-14 | 40.0% | `3-4-4-4-0` | **-70.4 ± 106.3** | 8.4% |
| `M4-200k (MCTS-64)` vs `Stockfish-1320` | 30 (15) | 26-3-1 | 91.7% | `0-0-1-3-11` | **+416.6 ± 312.5** | 100.0% |
| `M4-200k (MCTS-64)` vs `Stockfish-1500` | 30 (15) | 16-8-6 | 66.7% | `1-3-1-5-5` | **+120.4 ± 143.2** | 97.3% |
| `M4-200k (MCTS-64)` vs `Stockfish-1700` | 30 (15) | 9-11-10 | 48.3% | `3-1-6-4-1` | **-11.6 ± 111.3** | 41.6% |

**Cách đọc nhanh:** `LOS > 95%` (hoặc khoảng 95% CI không chứa `0`) cho thấy tác nhân A **thực sự mạnh hơn B có ý nghĩa thống kê**, không phải do may mắn ngẫu nhiên.

## 5. So Sánh Chỉ Số Offline (`test.json`) vs Sức Cờ Online (Elo)

| Checkpoint | Kiến trúc | Policy Top-1 | Policy Top-5 | WDL Acc | Value MSE | Plies MAE | Policy Elo | MCTS Elo | ΔElo nhờ MCTS+WDLP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M4-10k` | `v2/krb/wdlp` | 39.20% | 76.34% | 50.30% | 0.5149 | 22.52 | 1105 ± 63 | 1200 ± 50 | **+95** |
| `M4-200k` | `v2/krb/wdlp` | 50.34% | 88.83% | 51.77% | 0.5026 | 22.90 | 1538 ± 55 | 1644 ± 56 | **+106** |

### Nhận xét chính từ dữ liệu thực nghiệm

- **Tác động của mở rộng dữ liệu (`M4-10k` → `M4-200k`):** Tăng Policy Top-1 thêm **+11.14%** giúp sức cờ tăng vượt bậc **+434 Elo** ở chế độ `Policy` và **+445 Elo** ở chế độ `MCTS`.
- **Tác động của MCTS PUCT + nhánh Value WDLP:** Chỉ với `64` lượt mô phỏng/nước, tìm kiếm MCTS khai thác đầu ra `WDLP` giúp tăng sức cờ ổn định **+95 Elo** trên `M4-10k` và **+106 Elo** trên `M4-200k`.
- **Tương quan Offline vs Online:** `Policy Top-1 / Top-5` phản ánh rõ năng lực trực giác (0-search), trong khi sự cải thiện thêm ~100 Elo khi bật MCTS chứng minh nhánh `WDLP` đã học được hàm đánh giá thế cờ có ích cho tìm kiếm cây.

## 6. Chẩn Đoán Tàn Cuộc Tượng Khác Màu (Paper 1 — Table 11)

Bài báo *Czech et al. (2024)* dùng **20 thế tàn cuộc Tượng khác màu** từ Wikipedia (15 thế lý thuyết **Hòa** — pháo đài bất khả xâm phạm, và 5 thế **Thắng**) để kiểm tra xem Value head có hiểu khái niệm hòa cờ chiến lược hay không. Giá trị lý tưởng: `Mean |v| (Draws)` càng gần **0** càng tốt (↓), `Mean |v| (Wins)` càng gần **1** càng tốt (↑).

![So sánh chẩn đoán tàn cuộc OCB Table 11](ocb_endgame_comparison.png)

| Mô hình | Mean \|v\| trên 15 thế Hòa (↓) | Mean \|v\| trên 5 thế Thắng (↑) | Đúng dấu 5 thế Thắng |
|---|---:|---:|---:|
| `M4-10k` | **0.6464** | **0.5456** | 100% (5/5) |
| `M4-200k` | **0.6339** | **0.5655** | 100% (5/5) |
| *AlphaZero (Paper 1)* (Tham chiếu Paper 1) | 0.4472 | 0.5192 | 100% (5/5) |
| *AlphaZero-FX (Paper 1)* (Tham chiếu Paper 1) | 0.3988 | 0.5186 | 100% (5/5) |

## 7. Đo Tốc Độ Suy Luận & Thông Lượng (`CHECKLIST_TRAIN.md`)

![Độ trễ và thông lượng suy luận](latency_throughput.png)

| Mô hình | Thiết bị | Precision | Batch Size | Latency (ms/batch) | ms / thế cờ | Thông lượng (pos/s) | Peak VRAM (MB) |
|---|---|---|---:|---:|---:|---:|---:|
| `v2-krb` | `cuda` | `fp32` | 1 | 9.95 | 9.946 | **101** | 17.5 |
| `v2-krb` | `cuda` | `fp32` | 16 | 8.60 | 0.537 | **1,861** | 22.0 |
| `v2-krb` | `cuda` | `fp32` | 64 | 20.35 | 0.318 | **3,145** | 38.3 |
| `v2-krb` | `cuda` | `fp16` | 1 | 10.27 | 10.271 | **97** | 21.0 |
| `v2-krb` | `cuda` | `fp16` | 16 | 11.36 | 0.710 | **1,408** | 21.6 |
| `v2-krb` | `cuda` | `fp16` | 64 | 19.36 | 0.302 | **3,306** | 29.1 |
| `v2-krb` | `cpu` | `fp32` | 1 | 30.20 | 30.196 | **33** | — |
| `v2-krb` | `cpu` | `fp32` | 16 | 70.78 | 4.424 | **226** | — |
| `v2-krb` | `cpu` | `fp32` | 64 | 257.98 | 4.031 | **248** | — |

### Tốc độ thực tế trong giải đấu

| Tác nhân | Tổng nước đi | Trung bình (ms/nước) | Tổng lượt NN eval | Tốc độ MCTS (nodes/s) |
|---|---:|---:|---:|---:|
| `M4-10k (Policy)` | 6,824 | 15.6 | 6,646 | — |
| `M4-10k (MCTS-64)` | 6,662 | 174.3 | 408,054 | 359.2 |
| `M4-200k (Policy)` | 7,510 | 15.0 | 7,451 | — |
| `M4-200k (MCTS-64)` | 6,725 | 184.0 | 411,874 | 345.5 |
| `Stockfish-1320` | 4,660 | 33.8 | 0 | — |
| `Stockfish-1500` | 4,895 | 33.5 | 0 | — |
| `Stockfish-1700` | 4,827 | 32.5 | 0 | — |

## 8. Giới Hạn Thực Nghiệm & Cách Chạy Lại Cho M1–M4

- **Độ bất định (95% CI):** Sai số ước lượng Elo phụ thuộc trực tiếp vào số cặp khai cuộc. Khi ghép đủ 4 mô hình **M1–M4** để nộp bài cuối kỳ, khuyến nghị chạy `--openings 40` (80 ván/cặp) hoặc `--openings 50` (100 ván/cặp như Paper 2) trên RTX 4050 để thu hẹp CI xuống dưới ±35 Elo.
- **Sự khác biệt với Paper 1 & Paper 2:** Mô hình trong repo học có giám sát (Supervised Learning) từ PGN người chơi KingBase với không gian hành động 4.672 logits (AlphaZero), chưa qua vòng lặp Reinforcement Learning self-play. Vì vậy, điểm Elo tuyệt đối phản ánh sức mạnh **Imitation Learning + MCTS nông**, không phải ngưỡng Elo của AlphaZero/Lc0 self-play.
- **Kiểm chứng độc lập:** Toàn bộ ván đấu đã được xuất chuẩn PGN tại `games.pgn`. Ngoài ra, repo cung cấp sẵn `scripts/uci_engine.py` để cắm thẳng bất kỳ checkpoint nào vào **Fastchess**, **CuteChess-CLI**, hoặc **Ordo**.

### Lệnh chạy lại khi đủ 4 checkpoint M1–M4

```powershell
.\.venv\Scripts\python.exe scripts/eval_elo.py --checkpoints M1=checkpoints/m1/best.pt M2=checkpoints/m2/best.pt M3=checkpoints/m3/best.pt M4=checkpoints/m4_kingbase200k/best.pt --openings 40 --mcts-sims 64 --stockfish-elos 1320 1500 1700 --out-dir results/elo_eval_m1_m4
```
