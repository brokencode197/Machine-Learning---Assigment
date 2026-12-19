# Hướng dẫn chạy `scripts/preprocess.py`

Script `scripts/preprocess.py` là CLI entry point gọi `chessnet.data.preprocess.main()`, dùng để tiền xử lý các file `.pgn` (KingBase / Lichess) thành dataset dạng **NPY-sharded** hỗ trợ cả biểu diễn **Lc0 (112 planes)** và **FX (51 planes)** cùng mặt nạ nước đi hợp lệ (CSR legal move masks).

---

## 1. Lệnh chạy nhanh

### Khuyến nghị: Nén tối đa 4-bit (`71 B / sample`)
```bash
python scripts/preprocess.py \
    --pgn-dir <thu_muc_chua_pgn> \
    --out-dir dataset/kingbase_packed4 \
    --pattern "KingBaseLite2019-*.pgn" \
    --max-games 30000 \
    --min-elo 2200 \
    --compact-board \
    --seed 42
```

### Chế độ mặc định (shuffle sẵn, lưu đủ lịch sử trong từng record — `806 B / sample`)
```bash
python scripts/preprocess.py \
    --pgn-dir <thu_muc_chua_pgn> \
    --out-dir dataset/kingbase_30k \
    --max-games 30000 \
    --min-elo 2200 \
    --seed 42
```

### Lấy toàn bộ ván hợp lệ, kể cả cờ nhanh (rapid/blitz/bullet)
```bash
python scripts/preprocess.py \
    --pgn-dir <thu_muc_chua_pgn> \
    --out-dir dataset/all_games \
    --pattern "*.pgn" \
    --max-games -1 \
    --min-elo 2000 \
    --allow-fast-games \
    --compact-board
```

---

## 2. Chi tiết toàn bộ tham số CLI

| Tham số | Kiểu | Mặc định | Mô tả chi tiết |
| :--- | :--- | :--- | :--- |
| `--pgn-dir` | `Path` | `.` | Thư mục chứa các file `.pgn` đầu vào. |
| `--out-dir` | `Path` | *(bắt buộc)* | Thư mục xuất dữ liệu đã xử lý (`metadata.json` và các thư mục `train/`, `val/`, `test/`). |
| `--pattern` | `str` | `KingBaseLite2019-*.pgn` | Glob pattern để lọc file `.pgn` trong `--pgn-dir` (vd: `"*.pgn"`). |
| `--max-games` | `int` | `30000` | Tổng số ván hợp lệ muốn giữ lại trên tất cả file `.pgn` (được phân bổ tỉ lệ theo dung lượng từng file). Truyền **`-1`** để lấy toàn bộ. |
| `--min-elo` | `int` | `2200` | Elo tối thiểu cho **cả hai kỳ thủ** (Trắng và Đen). Truyền `0` để tắt lọc Elo. |
| `--min-plies` | `int` | `10` | Số nửa nước đi (half-moves/plies) tối thiểu để giữ lại 1 ván cờ. |
| `--allow-fast-games` | `flag` | `False` | Tắt bộ lọc chỉ giữ cờ tiêu chuẩn (`classical_only`), cho phép đưa thêm các ván rapid / blitz / bullet vào dataset. |
| `--min-time-control` | `int` | `1500` | Thời gian ước tính tối thiểu (giây) theo công thức `base + 40 * inc` khi tag `TimeControl` tồn tại trong PGN (chỉ áp dụng khi **không** bật `--allow-fast-games`). |
| `--no-dedup` | `flag` | `False` | Tắt bước loại bỏ các ván cờ trùng lặp theo chuỗi nước đi chuẩn (canonical move-sequence deduplication). |
| `--sampling` | `reservoir \| first` | `reservoir` | Chiến lược chọn ván trong từng file khi có `--max-games`: `reservoir` lấy mẫu ngẫu nhiên đồng đều trên toàn file; `first` lấy các ván hợp lệ đầu tiên. |
| `--skip-opening-plies` | `int` | `0` | Số nửa nước khai cuộc đầu mỗi ván muốn bỏ qua (không lưu thành sample). |
| `--sample-rate` | `float` | `1.0` | Xác suất giữ lại mỗi thế cờ trong khoảng `(0, 1]`. |
| `--train-ratio` | `float` | `0.90` | Tỉ lệ số ván đưa vào tập `train`. |
| `--val-ratio` | `float` | `0.05` | Tỉ lệ số ván đưa vào tập `val` (phần còn lại `1 - train_ratio - val_ratio` vào tập `test`). |
| `--seed` | `int` | `42` | Random seed cho lấy mẫu, chia split theo ván và xáo trộn trong shard. |
| `--game-order` | `flag` | `False` | Lưu các thế cờ theo đúng thứ tự ván (mỗi bàn cờ chỉ lưu 1 lần) và tái tạo lịch sử 8 nước khi load dữ liệu. |
| `--compact-board` | `flag` | `False` | Nén bàn cờ còn **4 bit / ô** (`32 B` thay vì `96 B` bitboard) để giảm tối đa dung lượng ổ đĩa. **Tự động bật `--game-order`.** |
| `--shard-size` | `int` | `65536` | Số thế cờ tối đa trên mỗi shard `.npy`. |
| `--num-workers` | `int` | `1` | Số worker process chạy song song (`0` = tự động dùng toàn bộ nhân CPU `os.cpu_count()`, `1` = chạy đơn tiến trình). |
| `--chunk-size` | `int` | `64` | Số ván gom trong mỗi chunk gửi sang worker khi `--num-workers > 1`. |

---

## 3. So sánh 3 chế độ lưu trữ

| Chế độ | Cờ CLI | Kích thước / sample | Cách lưu |
| :--- | :--- | :--- | :--- |
| **Mặc định** | *(không bật cờ)* | **806 bytes** | Xáo trộn sẵn từng mẫu; mỗi record lưu đủ lịch sử (`lc0_bits`) |
| **Game order** | `--game-order` | **135 bytes** | Lưu tuần tự theo ván; bitboards `12 × uint64` (96 B) |
| **Compact 4-bit** | `--compact-board` | **71 bytes** | Lưu tuần tự theo ván; bàn cờ nén 4-bit/ô (32 B) |

> **Lưu ý quan trọng:**
> - Khi bật `--game-order` hoặc `--compact-board`, **bắt buộc** giữ `--sample-rate 1.0` và `--skip-opening-plies 0` (vì cần các nước liền kề nguyên vẹn để tái tạo lịch sử bàn cờ khi load).
> - Khi train với dữ liệu `--game-order` / `--compact-board`, hãy dùng `ChessDataLoader` (có `BlockShuffleSampler`) để tráo ngẫu nhiên index khi đọc mà vẫn giữ hiệu năng I/O tốt cho `np.memmap`.
