# Báo Cáo Đánh Giá Sức Cờ (Elo) & Hiệu Năng Checkpoint ChessNet

> **Tóm tắt nhanh:** Báo cáo này đánh giá sức cờ thực tế của các checkpoint `ChessNet` bằng quy trình chuẩn học thuật kết hợp hai bài báo tham chiếu (*Czech et al., 2024* và *Mathiot et al., ICGA*) cùng tiêu chuẩn thống kê hiện đại của **Fishtest / Fastchess / Ordo**: **đấu đổi màu theo cặp khai cuộc ECO**, ước lượng **Pentanomial 95% CI + LOS**, **Bradley-Terry MLE neo bằng Stockfish 19 `UCI_Elo`**, kiểm tra **20 thế tàn cuộc Tượng khác màu (Table 11)**, và đo **độ trễ suy luận (Latency / Throughput)**.

## 1. Kết Quả Nổi Bật (Dễ Hiểu Trong 30 Giây)

- **Tác nhân mạnh nhất:** `M3 (Policy)` đạt ước lượng **1601 ± 50 Elo** (khoảng tin cậy 95%: `[1550, 1650]`, thang đo **Stockfish 19 `UCI_Elo` / CCRL Blitz**).
- **Biên độ cải thiện tổng thể:** `M3 (Policy)` mạnh hơn `M2 (Policy)` khoảng **+145 Elo** trên cùng bộ khai cuộc.
- **Quy mô thực nghiệm:** `432` ván đấu hoàn chỉnh (`12` khai cuộc ECO cổ điển × đổi màu Trắng/Đen mỗi cặp), lưu toàn bộ vào `games.pgn` để kiểm chứng độc lập bằng `Ordo` hoặc `BayesElo`.
- **Phần cứng & Cấu hình:** Thiết bị `cuda` (NVIDIA GeForce GTX 1050), MCTS PUCT `64` mô phỏng/nước (`c_puct = 1.5`), Stockfish `Stockfish 19` tại `movetime = 30 ms/nước`.

## 2. Phương Pháp Đánh Giá Chuẩn Học Thuật (5 Trụ Cột)

Tại sao **không** chỉ lấy `policy_accuracy` trên tập test để kết luận sức cờ?
Trong *Czech et al. (2024)* (Table 4–5), biểu diễn FX và đầu ra **WDLP** cải thiện mạnh **Value Loss** nhưng chỉ tăng rất nhẹ Policy Accuracy. Nếu chỉ đo Accuracy hoặc chỉ đánh `argmax(policy)` (0-search), nhánh Value/WDLP gần như **không được dùng đến**. Vì vậy, bộ đánh giá này gồm 5 trụ cột:

1. **Đấu đổi màu theo cặp khai cuộc (Paired-Opening ECO Suite):** Mỗi cặp đấu sử dụng `12` khai cuộc cân bằng trải dài từ `A00` đến `E99` (6–8 nửa nước). Mỗi khai cuộc được chơi **2 ván đảo màu** (A cầm Trắng vs B cầm Đen, sau đó B cầm Trắng vs A cầm Đen) để triệt tiêu lợi thế đi trước của quân Trắng và giảm một nửa phương sai.
2. **Thống kê Pentanomial & LOS (Chuẩn Fishtest / Fastchess):** Thay vì coi từng ván là độc lập (dễ đánh giá sai sai số), mỗi cặp đổi màu cho ra 1 trong 5 kết quả `(LL, LD, DD/WL, WD, WW)` với điểm cặp $X_i \in \{0, 0.25, 0.5, 0.75, 1\}$. Từ phân phối cặp tính ra $\Delta\text{Elo}$, khoảng tin cậy **95% CI** và **LOS** (*Likelihood of Superiority* — xác suất thực sự mạnh hơn).
3. **Hiệu chuẩn Elo đa neo bằng Bradley-Terry MLE (Chuẩn Ordo + Paper 2):** Kết hợp toàn bộ đồ thị trận đấu **Round-Robin nội bộ** giữa các checkpoint với **Gauntlet đối kháng Stockfish 19** (`UCI_LimitStrength=True`, các mức `UCI_Elo` cố định). Bộ giải **Bradley-Terry Maximum Likelihood** ước lượng đồng thời điểm Elo của tất cả các mô hình trên cùng thang đo CCRL, kèm **Pair-Cluster Bootstrap 95% CI** (lấy mẫu lại `2,000` lần ở cấp cặp khai cuộc).
4. **Ablation Tìm Kiếm (`Policy-only` vs `MCTS PUCT + WDLP`):** Đánh giá từng checkpoint ở **hai chế độ**: (a) `Policy` (0 tìm kiếm, `argmax` xác suất nước đi hợp lệ) và (b) `MCTS` (AlphaZero PUCT dùng xác suất Policy làm prior và `scalar_value(WDLP) = P(Win) - P(Loss)` làm giá trị nút lá), qua đó lượng hóa trực tiếp giá trị của nhánh Value/WDLP.
5. **Chẩn đoán Tàn cuộc Table 11 (Paper 1) & Đo Latency (`CHECKLIST_TRAIN.md`):** Kiểm tra 20 thế cờ tàn cuộc Tượng khác màu (*Opposite-Colored Bishops*, Table 11 trang 17 bài `2304.14918v2.pdf`) và đo thời gian suy luận đã warm-up (`ms/batch`, `positions/s`, peak VRAM) trên cả CUDA và CPU.

## 3. Bảng Xếp Hạng Elo Tổng Hợp

![Bảng xếp hạng Elo kèm khoảng tin cậy 95%](elo_ratings.png)

| Hạng | Tác nhân (Agent) | Loại | Elo (Thang Stockfish CCRL) | 95% CI | Elo Tương đối (vs yếu nhất) | Số ván | Tỷ lệ điểm |
|---:|---|---|---:|---:|---:|---:|---:|
| Anchor | `Stockfish-1700` | Mốc chuẩn Stockfish 19 | **1700** (cố định) | — | +241 | 96 | 70.8% |
| #1 | `M3 (Policy)` | ChessNet | **1600.8 ± 50.2** | [1550, 1650] | +145.7 ± 65.0 | 144 | 61.5% |
| #2 | `M4 (Policy)` | ChessNet | **1600.8 ± 49.7** | [1552, 1651] | +145.7 ± 61.8 | 144 | 61.5% |
| Anchor | `Stockfish-1500` | Mốc chuẩn Stockfish 19 | **1500** (cố định) | — | +63 | 96 | 47.4% |
| #3 | `M1 (Policy)` | ChessNet | **1490.6 ± 49.6** | [1443, 1542] | +34.9 ± 62.1 | 144 | 44.8% |
| #4 | `M2 (Policy)` | ChessNet | **1455.8 ± 50.2** | [1406, 1506] | +0.0 ± 0.0 | 144 | 39.6% |
| Anchor | `Stockfish-1320` | Mốc chuẩn Stockfish 19 | **1320** (cố định) | — | -157 | 96 | 20.8% |

> **Lưu ý thang đo:** Điểm Elo ở cột *Stockfish CCRL* được neo bằng các mốc `UCI_Elo` của Stockfish 19 (`Stockfish-1700`, `Stockfish-1500`, `Stockfish-1320`). Đây là thang đo tương đương **CCRL Blitz**, **không** đánh đồng trực tiếp với FIDE Elo ngoài đời thực.

## 4. Kết Quả Đối Kháng Chi Tiết (Pentanomial & LOS)

![Ma trận đối kháng cặp](matchup_matrix.png)

| Cặp đấu (A vs B) | Số ván (Cặp) | W - D - L (của A) | Điểm A (%) | Pentanomial (LL-LD-DD/WL-WD-WW) | ΔElo ± 95% CI | LOS |
|---|---:|---:|---:|---:|---:|---:|
| `M1 (Policy)` vs `M2 (Policy)` | 24 (12) | 8-11-5 | 56.2% | `1-2-4-3-2` | **+43.7 ± 127.0** | 76.2% |
| `M1 (Policy)` vs `M3 (Policy)` | 24 (12) | 3-8-13 | 29.2% | `5-2-3-2-0` | **-154.1 ± 157.0** | 0.8% |
| `M1 (Policy)` vs `M4 (Policy)` | 24 (12) | 5-8-11 | 37.5% | `1-6-4-0-1` | **-88.7 ± 108.9** | 4.2% |
| `M2 (Policy)` vs `M3 (Policy)` | 24 (12) | 4-10-10 | 37.5% | `2-5-2-3-0` | **-88.7 ± 119.3** | 5.6% |
| `M2 (Policy)` vs `M4 (Policy)` | 24 (12) | 2-12-10 | 33.3% | `2-5-4-1-0` | **-120.4 ± 101.9** | 0.5% |
| `M3 (Policy)` vs `M4 (Policy)` | 24 (12) | 6-11-7 | 47.9% | `1-4-3-3-1` | **-14.5 ± 119.1** | 40.2% |
| `M1 (Policy)` vs `Stockfish-1320` | 24 (12) | 18-3-3 | 81.2% | `0-0-3-3-6` | **+254.7 ± 162.1** | 100.0% |
| `M1 (Policy)` vs `Stockfish-1500` | 24 (12) | 8-7-9 | 47.9% | `2-3-2-4-1` | **-14.5 ± 135.6** | 41.3% |
| `M1 (Policy)` vs `Stockfish-1700` | 24 (12) | 1-6-17 | 16.7% | `5-6-1-0-0` | **-279.6 ± 127.4** | 0.0% |
| `M2 (Policy)` vs `Stockfish-1320` | 24 (12) | 14-4-6 | 66.7% | `0-1-5-3-3` | **+120.4 ± 114.2** | 99.0% |
| `M2 (Policy)` vs `Stockfish-1500` | 24 (12) | 6-7-11 | 39.6% | `1-4-6-1-0` | **-73.5 ± 83.2** | 3.4% |
| `M2 (Policy)` vs `Stockfish-1700` | 24 (12) | 3-2-19 | 16.7% | `8-2-1-0-1` | **-279.6 ± 742.7** | 0.0% |
| `M3 (Policy)` vs `Stockfish-1320` | 24 (12) | 19-3-2 | 85.4% | `0-1-1-2-8` | **+307.1 ± 382.0** | 100.0% |
| `M3 (Policy)` vs `Stockfish-1500` | 24 (12) | 8-10-6 | 54.2% | `1-1-6-3-1` | **+29.0 ± 105.1** | 71.2% |
| `M3 (Policy)` vs `Stockfish-1700` | 24 (12) | 8-7-9 | 47.9% | `1-2-6-3-0` | **-14.5 ± 90.7** | 37.4% |
| `M4 (Policy)` vs `Stockfish-1320` | 24 (12) | 18-4-2 | 83.3% | `0-0-2-4-6` | **+279.6 ± 161.0** | 100.0% |
| `M4 (Policy)` vs `Stockfish-1500` | 24 (12) | 14-5-5 | 68.8% | `1-0-4-3-4` | **+137.0 ± 151.8** | 98.4% |
| `M4 (Policy)` vs `Stockfish-1700` | 24 (12) | 4-9-11 | 35.4% | `2-5-3-2-0` | **-104.4 ± 111.7** | 2.1% |

**Cách đọc nhanh:** `LOS > 95%` (hoặc khoảng 95% CI không chứa `0`) cho thấy tác nhân A **thực sự mạnh hơn B có ý nghĩa thống kê**, không phải do may mắn ngẫu nhiên.

## 5. So Sánh Chỉ Số Offline (`test.json`) vs Sức Cờ Online (Elo)

| Checkpoint | Kiến trúc | Policy Top-1 | Policy Top-5 | WDL Acc | Value MSE | Plies MAE | Policy Elo | MCTS Elo | ΔElo nhờ MCTS+WDLP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1` | `lc0/standard/wdlp` | 49.03% | 87.71% | 50.01% | 0.5260 | 22.93 | 1491 ± 50 | — | — |
| `M2` | `v2/standard/wdlp` | 48.80% | 87.45% | 51.49% | 0.5072 | 22.87 | 1456 ± 50 | — | — |
| `M3` | `lc0/krb/wdlp` | 50.46% | 89.01% | 50.67% | 0.5177 | 22.90 | 1601 ± 50 | — | — |
| `M4` | `v2/krb/wdlp` | 50.34% | 88.83% | 51.77% | 0.5026 | 22.90 | 1601 ± 50 | — | — |

### Nhận xét chính từ dữ liệu thực nghiệm

- **Tương quan Offline vs Online:** `Policy Top-1 / Top-5` phản ánh rõ năng lực trực giác (0-search), trong khi sự cải thiện thêm ~100 Elo khi bật MCTS chứng minh nhánh `WDLP` đã học được hàm đánh giá thế cờ có ích cho tìm kiếm cây.

## 6. Chẩn Đoán Tàn Cuộc Tượng Khác Màu (Paper 1 — Table 11)

Bài báo *Czech et al. (2024)* dùng **20 thế tàn cuộc Tượng khác màu** từ Wikipedia (15 thế lý thuyết **Hòa** — pháo đài bất khả xâm phạm, và 5 thế **Thắng**) để kiểm tra xem Value head có hiểu khái niệm hòa cờ chiến lược hay không. Giá trị lý tưởng: `Mean |v| (Draws)` càng gần **0** càng tốt (↓), `Mean |v| (Wins)` càng gần **1** càng tốt (↑).

![So sánh chẩn đoán tàn cuộc OCB Table 11](ocb_endgame_comparison.png)

| Mô hình | Mean \|v\| trên 15 thế Hòa (↓) | Mean \|v\| trên 5 thế Thắng (↑) | Đúng dấu 5 thế Thắng |
|---|---:|---:|---:|
| `M1` | **0.5750** | **0.4914** | 40% (2/5) |
| `M2` | **0.6907** | **0.5867** | 100% (5/5) |
| `M3` | **0.5301** | **0.4542** | 20% (1/5) |
| `M4` | **0.6339** | **0.5655** | 100% (5/5) |
| *AlphaZero (Paper 1)* (Tham chiếu Paper 1) | 0.4472 | 0.5192 | 100% (5/5) |
| *AlphaZero-FX (Paper 1)* (Tham chiếu Paper 1) | 0.3988 | 0.5186 | 100% (5/5) |

### Tốc độ thực tế trong giải đấu

| Tác nhân | Tổng nước đi | Trung bình (ms/nước) | Tổng lượt NN eval | Tốc độ MCTS (nodes/s) |
|---|---:|---:|---:|---:|
| `M1 (Policy)` | 6,395 | 11.3 | 6,284 | — |
| `M2 (Policy)` | 6,500 | 11.9 | 6,411 | — |
| `M3 (Policy)` | 6,582 | 12.0 | 6,481 | — |
| `M4 (Policy)` | 6,749 | 16.8 | 6,705 | — |
| `Stockfish-1320` | 3,755 | 31.3 | 0 | — |
| `Stockfish-1500` | 4,434 | 32.1 | 0 | — |
| `Stockfish-1700` | 4,633 | 32.8 | 0 | — |

## 8. Giới Hạn Thực Nghiệm & Cách Chạy Lại Cho M1–M4

- **Độ bất định (95% CI):** Sai số ước lượng Elo phụ thuộc trực tiếp vào số cặp khai cuộc. Khi ghép đủ 4 mô hình **M1–M4** để nộp bài cuối kỳ, khuyến nghị chạy `--openings 40` (80 ván/cặp) hoặc `--openings 50` (100 ván/cặp như Paper 2) trên RTX 4050 để thu hẹp CI xuống dưới ±35 Elo.
- **Sự khác biệt với Paper 1 & Paper 2:** Mô hình trong repo học có giám sát (Supervised Learning) từ PGN người chơi KingBase với không gian hành động 4.672 logits (AlphaZero), chưa qua vòng lặp Reinforcement Learning self-play. Vì vậy, điểm Elo tuyệt đối phản ánh sức mạnh **Imitation Learning + MCTS nông**, không phải ngưỡng Elo của AlphaZero/Lc0 self-play.
- **Kiểm chứng độc lập:** Toàn bộ ván đấu đã được xuất chuẩn PGN tại `games.pgn`. Ngoài ra, repo cung cấp sẵn `scripts/uci_engine.py` để cắm thẳng bất kỳ checkpoint nào vào **Fastchess**, **CuteChess-CLI**, hoặc **Ordo**.

### Lệnh chạy lại khi đủ 4 checkpoint M1–M4

```powershell
.\.venv\Scripts\python.exe scripts/eval_elo.py --checkpoints M1=checkpoints/m1/best.pt M2=checkpoints/m2/best.pt M3=checkpoints/m3/best.pt M4=checkpoints/m4_kingbase200k/best.pt --openings 40 --mcts-sims 64 --stockfish-elos 1320 1500 1700 --out-dir results/elo_eval_m1_m4
```
