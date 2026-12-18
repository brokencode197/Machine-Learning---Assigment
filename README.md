# AlphaVile / AlphaZero-FX (PyTorch)

**Representation Matters for Mastering Chess: Improved Feature Representation in AlphaZero Outperforms Switching to Transformers** ([arXiv:2304.14918v2](https://arxiv.org/abs/2304.14918)).

---

## 1. Cài đặt môi trường

```powershell
# 1. Tạo môi trường ảo
uv venv .venv --python 3.12 --seed

# 2. Kích hoạt môi trường (PowerShell)
.\.venv\Scripts\Activate.ps1
# (Nếu dùng Command Prompt: .venv\Scripts\activate.bat)

# 3. Cài PyTorch CUDA 12.4
uv pip install --python .venv\Scripts\python.exe "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124

# 4. Cài các thư viện còn lại và gói nội bộ chessnet (editable)
uv pip install --python .venv\Scripts\python.exe python-chess numpy tqdm pyyaml matplotlib pandas captum tensorboard pytest
uv pip install --python .venv\Scripts\python.exe --no-deps --no-build-isolation -e .
```

Kiểm tra cài đặt và bộ unit test:

```powershell
pytest -v
```

---

## 2. Biểu diễn dữ liệu (Input Representation & Targets)

Cài đặt bám sát **Table 3** của bài báo, **lược bỏ plane `is960`** (chỉ dùng cho cờ vua tiêu chuẩn). Mọi mặt phẳng không gian đều được chuẩn hóa về **góc nhìn của bên đến lượt đi (`P1`)** (khi Đen đi, bàn cờ được lật dọc `rank -> 7 - rank`, giữ nguyên cột `a..h` để bảo toàn hướng nhập thành).

| Phiên bản | Số plane | Shape | Mô tả |
|---|---:|---|---|
| **`v1`** (Baseline) | **38** | `(38, 8, 8)` | Table 3 V1.0 bỏ `is960`: quân P1/P2 (`12`), lặp thế (`2`), en-passant (`1`), `Color*` (`1`), `Total move count*` (`1`), quyền nhập thành (`4`), `No-progress count*` (`1`), lịch sử 8 nước gần nhất (`16`). |
| **`v2`** (FX) | **51** | `(51, 8, 8)` | Table 3 V2.0 bỏ `is960`, bỏ `Color*` và `Total move count*`, thêm **15 FX-planes**: `P1/P2 piece mask` (`2`), `Checkerboard` (`1`), `P1 Material difference*` (`5`), `Opposite color bishops*` (`1`), `Checkers` (`1`), `P1 material count*` (`5`). |

- Các plane kiểu `int` (`No-progress count*`, `Total move count*`, `Material difference*`, `Material count*`) đều được scale về **`[-1.0, 1.0]`**.
- **Nhãn huấn luyện trích xuất cho mỗi thế cờ:**
  - `policy`: chỉ số nguyên trong `[0, 4671]` theo chuẩn **AlphaZero (`8 × 8 × 73`)** ở góc nhìn `P1`.
  - `wdl`: kết quả cuối ván theo góc nhìn `P1` — `0 = Thua (Loss)`, `1 = Hòa (Draw)`, `2 = Thắng (Win)`.
  - `value`: giá trị scalar `wdl - 1 ∈ {-1.0, 0.0, +1.0}` (dùng cho MSE value head).
  - `plies_left`: số nửa nước còn lại đến hết ván (chia cho `ply_scale=100.0`, clip tối đa `2.0` mặc định cho WDLP head).

---

## 3. Preprocessing dữ liệu PGN

### Cơ chế xử lý (`src/chessnet/data/preprocess.py`)
- **Cân bằng theo mã khai cuộc (ECO):** Các file `KingBaseLite2019-A00-A39.pgn` … `E60-E99.pgn` được phân chia theo nhóm khai cuộc. Script tự động phân bổ quota số ván **tỷ lệ theo dung lượng từng file** trên toàn bộ 15 file để tập train/val/test đủ mọi loại khai cuộc.
- **Chia tập theo ván (Game-level split):** Toàn bộ các thế cờ trong cùng một ván chỉ thuộc về đúng 1 tập (`train` / `val` / `test`), tránh rò rỉ dữ liệu (data leakage).
- **Lọc chất lượng:** Chỉ giữ ván cờ chuẩn (`Standard`), có kết quả rõ ràng (`1-0`, `0-1`, `1/2-1/2`), hai kỳ thủ đạt `Elo >= min_elo`, và độ dài `>= min_plies`. Mở file bằng `encoding="latin-1"` để xử lý tên kỳ thủ có dấu trong KingBase.
- **Lưu nén 1 lần, dùng cho cả `v1` và `v2`:** Mỗi thế cờ được lưu thành 1 bản ghi nhị phân cố định **133 byte** (`RECORD_DTYPE` trong `src/chessnet/data/storage.py`), ghi dạng streaming với RAM đệm ~8.7 MB (~133 MB cho 1 triệu thế cờ).

### Lệnh chạy Preprocessing

Đặt các file `KingBaseLite2019-*.pgn` trong `datasets/raw/kingbase/`, sau đó chạy từ thư mục gốc repo trong Bash (đã activate môi trường ảo):

```bash
# Chạy thử nhanh (1.000 ván, ~10 giây, ~12 MB) để kiểm tra pipeline
python scripts/preprocess.py \
    --pgn-dir datasets/raw/kingbase \
    --out-dir data/kingbase_1k \
    --max-games 1000 \
    --min-elo 2200 \
    --seed 42

# Khuyên dùng cho train chính (30.000 ván ≈ 2.8M thế cờ, ~5.5 phút, ~370 MB)
python scripts/preprocess.py \
    --pgn-dir datasets/raw/kingbase \
    --out-dir data/kingbase_30k \
    --max-games 30000 \
    --min-elo 2200 \
    --seed 42

# Bản lớn hơn cho RTX 4050 (50.000 ván ≈ 4.6M thế cờ, ~9 phút, ~615 MB)
python scripts/preprocess.py \
    --pgn-dir datasets/raw/kingbase \
    --out-dir data/kingbase_50k \
    --max-games 50000 \
    --min-elo 2200 \
    --seed 42
```

### Các tham số CLI chính

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--pgn-dir` | `.` | Thư mục chứa các file `.pgn` |
| `--out-dir` | *(bắt buộc)* | Thư mục xuất kết quả (`train.bin`, `val.bin`, `test.bin`, `meta.json`) |
| `--pattern` | `KingBaseLite2019-*.pgn` | Mẫu glob chọn file PGN (đổi thành `*.pgn` nếu dùng tập khác) |
| `--max-games` | `30000` | Tổng số ván hợp lệ giữ lại (truyền `-1` để xử lý toàn bộ) |
| `--min-elo` | `2200` | Elo tối thiểu của cả hai người chơi (`0` để tắt lọc Elo) |
| `--min-plies` | `10` | Số nửa nước tối thiểu của một ván |
| `--skip-opening-plies` | `0` | Bỏ qua `k` nửa nước đầu ván (nếu muốn giảm lặp khai cuộc) |
| `--sample-rate` | `1.0` | Xác suất giữ lại mỗi thế cờ trong ván `(0, 1]` |
| `--train-ratio` / `--val-ratio` | `0.90` / `0.05` | Tỷ lệ chia ván (phần còn lại là `test`, mặc định `0.05`) |
| `--seed` | `42` | Seed cố định để chia tập và trộn buffer tái lập được |

### Cấu trúc thư mục sau khi preprocess

```text
data/kingbase_30k/
├── train.bin    # Mảng bản ghi nhị phân 133 B/mẫu (đọc bằng np.memmap)
├── val.bin
├── test.bin
└── meta.json    # Thống kê số ván, số thế cờ, phân bố W/D/L, cấu hình lọc
```

---

## 4. Load Dataset trong PyTorch

Module `src/chessnet/data/dataset.py` cung cấp `ChessDataset` (dùng `np.memmap` mở lười — tốn gần như 0 RAM và tương thích `num_workers > 0` trên Windows). Chỉ cần đổi tham số `version="v1"` hoặc `version="v2"` trên **cùng một thư mục dữ liệu**:

```python
from torch.utils.data import DataLoader
from chessnet.data import ChessDataset, load_meta


def main():
    data_dir = "data/kingbase_30k"

    # Xem nhanh thống kê dataset từ meta.json
    meta = load_meta(data_dir)
    print("Splits:", meta["stats"]["splits"])

    # Load bản V1 (38 planes) cho baseline hoặc V2 (51 planes) cho FX
    train_ds = ChessDataset(
        data_dir=data_dir,
        split="train",
        version="v2",       # đổi thành "v1" để lấy (38, 8, 8)
        ply_scale=100.0,    # chia số nửa nước còn lại cho 100
        max_ply_norm=2.0,   # clip plies_left tối đa 2.0 (= 200 nửa nước)
    )
    val_ds = ChessDataset(data_dir=data_dir, split="val", version="v2")

    train_loader = DataLoader(
        train_ds,
        batch_size=512,
        shuffle=True,
        num_workers=2,         # giữ 2–4 để tiết kiệm RAM worker trên Windows
        prefetch_factor=2,
        pin_memory=True,
        persistent_workers=True,
    )

    batch = next(iter(train_loader))
    print("planes:    ", batch["planes"].shape, batch["planes"].dtype)          # (B, 51, 8, 8) float16 (2 B/elem)
    print("policy:    ", batch["policy"].shape, batch["policy"].dtype)          # (B,) int64 -> cắm thẳng CrossEntropyLoss
    print("wdl:       ", batch["wdl"].shape, batch["wdl"].dtype)                # (B,) int64 -> cắm thẳng CrossEntropyLoss
    print("value:     ", batch["value"].shape, batch["value"].dtype)            # (B,) float16 -> cắm thẳng MSELoss
    print("plies_left:", batch["plies_left"].shape, batch["plies_left"].dtype)  # (B,) float16 -> cắm thẳng MSELoss


if __name__ == "__main__":
    # Bắt buộc bọc trong __main__ trên Windows khi num_workers > 0
    main()
```

### Kiểm tra nhanh không cần PyTorch (`ChessNumpyDataset`)

```python
from chessnet.data import ChessNumpyDataset

ds = ChessNumpyDataset("data/kingbase_30k", split="val", version="v1")
sample = ds[0]
print(len(ds), sample["planes"].shape, sample["policy"], sample["wdl"], sample["plies_left"])
```

---

## 5. Mô hình AlphaZero-FX

Mạng ResNet trong starter ZIP đã được điều chỉnh để nhận trực tiếp input `v1` (38 plane) hoặc `v2` (51 plane) của dataset hiện tại. Cài PyTorch nếu môi trường chưa có:

```bash
pip install -e ".[model]"
```

Nếu dùng GPU NVIDIA, cần cài bản PyTorch hỗ trợ CUDA tương ứng với driver/GPU của máy. Kiểm tra CUDA có sẵn bằng `python -c "import torch; print(torch.cuda.is_available())"`; nếu không có, `--device auto` sẽ chọn CPU.

```python
from torch.utils.data import DataLoader
from chessnet.data import ChessDataset
from chessnet.models import ChessNet, NeuralPredictor
from chessnet.training import supervised_losses

dataset = ChessDataset("data/kingbase_1k", split="train", version="v2")
batch = next(iter(DataLoader(dataset, batch_size=8)))

model = ChessNet(version="v2", head="wdlp", channels=128, blocks=6)
policy_logits, value_output = model(batch["planes"])
loss = supervised_losses(policy_logits, value_output, batch)["loss"]
loss.backward()

predictor = NeuralPredictor(model)
```

Dùng `version="v1", head="mse"` cho baseline; `version="v2", head="wdlp"` cho FX. WDL logits theo thứ tự `loss, draw, win`, khớp nhãn trong `ChessDataset`. Predictor che các nước đi bất hợp lệ khi suy luận. ZIP không có pretrained weights; model khởi tạo ngẫu nhiên và cần huấn luyện trước khi dùng để chơi.

Huấn luyện một epoch trên train split (mặc định dataset 1k, model nhỏ để chạy thử). `--precision auto` (mặc định) dùng FP16 autocast + GradScaler trên CUDA và FP32 trên CPU:

Mặc định tổng loss là `0.98 × policy + 0.02 × MSE + 0.01 × WDL + 0.01 × plies`. Với head `mse`, hai thành phần WDL và plies bằng 0. Có thể chỉnh từng hệ số bằng `--policy-weight`, `--mse-weight`, `--wdl-weight`, `--plies-weight`.

```bash
python scripts/train.py \
    --data-dir data/kingbase_1k \
    --version v2 \
    --head wdlp \
    --epochs 1 \
    --batch-size 32 \
    --channels 16 \
    --blocks 2 \
    --device auto
```

Để bắt buộc dùng CUDA FP16, đặt hai tùy chọn cuối thành `--device cuda --precision fp16`; lệnh sẽ báo lỗi nếu CUDA không khả dụng.

Để chạy CPU rõ ràng, dùng `--device cpu --precision fp32`. Trên CUDA, autocast dùng FP16 cho các phép toán được hỗ trợ, còn trọng số và optimizer giữ FP32 để ổn định; đây không phải checkpoint trọng số half.

Checkpoint mặc định là `checkpoints/kingbase_1k_v2_wdlp.pt`; policy/MSE/WDL/plies loss và accuracy train/validation theo epoch nằm trong `checkpoints/kingbase_1k_v2_wdlp.metrics.json`. Xem metrics bằng:

```bash
python -m json.tool checkpoints/kingbase_1k_v2_wdlp.metrics.json
```

Có thể thêm `--max-batches 2 --checkpoint checkpoints/smoke.pt` để kiểm tra nhanh vài batch train và validation; metrics sẽ ở `checkpoints/smoke.metrics.json`. Đây là supervised training tối giản, không gồm AlphaZero self-play hay lịch learning-rate nâng cao.

## 6. Cấu trúc mã nguồn hiện tại

```text
├── scripts/
│   ├── preprocess.py                  # CLI chạy preprocess PGN
│   └── train.py                       # CLI supervised training
├── src/chessnet/
│   ├── encoding/
│   │   ├── planes.py                  # Encode bàn cờ V1 (38) & V2 (51), bỏ is960
│   │   └── policy_map.py              # AlphaZero 4672 move <-> index & legal_move_mask
│   └── data/
│       ├── storage.py                 # Định dạng nhị phân 133 B/mẫu & BufferedRecordWriter
│       ├── preprocess.py              # Đọc 15 file ECO cân bằng, chia theo ván
│       └── dataset.py                 # ChessDataset (PyTorch) & ChessNumpyDataset
│   ├── models/
│   │   ├── blocks.py                  # ResNet residual block
│   │   ├── network.py                 # ChessNet policy/value network
│   │   └── predictor.py               # Legal-move-masked inference
│   └── training/
│       └── losses.py                  # Supervised policy/value/WDL/plies losses
└── tests/
    ├── test_planes.py
    ├── test_policy_map.py
    ├── test_preprocess_and_dataset.py
    └── test_network.py
```
