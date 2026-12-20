# Hướng dẫn chạy `scripts/train.py`

Script `scripts/train.py` dùng để huấn luyện mô hình `ChessNet` (Supervised Learning) từ **file YAML cấu hình kiến trúc model** (`config/*.yaml`) kết hợp với các **tham số huấn luyện và runtime** truyền qua CLI.

---

## 1. Lệnh chạy mẫu đầy đủ tham số

### Chạy train từ đầu
```bash
python scripts/train.py \
    --config-model config/m4.yaml \
    --data-dir dataset/kingbase_10k \
    --dir-output checkpoints/m4_kingbase_10k \
    --epochs 10 \
    --batch-size 256 \
    --learning-rate 1e-3 \
    --regularization-rate 1e-4 \
    --policy-weight 0.988 \
    --value-weight 0.01 \
    --plies-weight 0.002 \
    --grad-clip 5.0 \
    --patience 5 \
    --validate-per-epoch 4 \
    --loss-per-epoch 20 \
    --num-workers 2 \
    --amp \
    --compile \
    --seed 42 \
    --device cuda \
    --evaluate-test
```

### Tiếp tục đúng cấu hình cũ (`--resume`)
Giữ nguyên các tham số như lần chạy trước và thêm `--resume`:
```bash
    --resume checkpoints/m4_kingbase_10k/latest.pt
```

### Train tiếp từ checkpoint với LR / dataset mới (`--init-from`)
Nạp lại trọng số + nối tiếp `history`, `train_loss_history`, `epoch`, `global_step`, `loss.png`, đồng thời tạo optimizer mới theo tham số CLI mới:
```bash
python scripts/train.py \
    --config-model config/m4.yaml \
    --data-dir dataset/kingbase_10k \
    --dir-output checkpoints/m4_kingbase_10k \
    --init-from checkpoints/m4_kingbase_10k/latest.pt \
    --epochs 20 \
    --batch-size 256 \
    --learning-rate 3e-4 \
    --num-workers 2 \
    --validate-per-epoch 4 \
    --loss-per-epoch 20 \
    --amp \
    --compile
```

---

## 2. Đặc tả toàn bộ tham số CLI

### A. Cấu hình Model & Đường dẫn
| Tham số | Kiểu / Giá trị | Mặc định | Mô tả |
| :--- | :--- | :--- | :--- |
| `--config-model` *(alias `--config`)* | `Path` | *(bắt buộc)* | Đường dẫn file YAML cấu hình kiến trúc model (vd: `config/m1.yaml`..`m4.yaml`). |
| `--data-dir` | `Path` | `dataset/kingbase_10k` | Thư mục dataset đã preprocess (chứa `metadata.json`, `train/`, `val/`, `test/`). |
| `--dir-output` | `Path` | `checkpoints/<model>_seed<seed>` | Thư mục lưu checkpoints, biểu đồ và metrics của lần chạy. |

### B. Siêu tham số Huấn luyện (Training Hyperparameters)
| Tham số | Kiểu / Giá trị | Mặc định | Mô tả |
| :--- | :--- | :--- | :--- |
| `--epochs` | `int > 0` | `10` | Tổng số epoch huấn luyện (khi dùng `--resume`/`--init-from`, đây là epoch đích muốn train tới). |
| `--batch-size` | `int > 0` | `256` | Kích thước mini-batch. |
| `--learning-rate` | `float > 0` | `1e-3` | Learning rate cho optimizer `AdamW`. |
| `--regularization-rate` *(alias `--weight-decay`)* | `float >= 0` | `1e-4` | Hệ số L2 weight decay cho `AdamW`. |
| `--policy-weight` | `float >= 0` | `0.988` | Trọng số loss của Policy head (masked Cross-Entropy). |
| `--value-weight` | `float >= 0` | `0.01` | Trọng số loss của Value / WDL head. |
| `--plies-weight` | `float >= 0` | `0.002` | Trọng số loss của Plies-left head (MSE). |
| `--grad-clip` | `float >= 0` | `5.0` | Giới hạn L2 norm của gradient trước `optimizer.step()` (`0` để tắt). |
| `--patience` | `int` | `5` | Số lần validation liên tiếp không giảm `val_loss` trước khi dừng sớm (`<= 0` để tắt early stopping). |

### C. Lịch Validation & Logging
| Tham số | Kiểu / Giá trị | Mặc định | Mô tả |
| :--- | :--- | :--- | :--- |
| `--validate-per-epoch` | `int > 0` | `1` | Số lần chạy validation mỗi epoch (`1` = cuối epoch; `>1` tự tính khoảng cách batch và luôn validate thêm ở cuối epoch). |
| `--loss-per-epoch` | `int > 0` | `None` | Số điểm training loss muốn ghi nhận & vẽ trên `loss.png` mỗi epoch (tự tính `interval = max(1, total_batches // loss_per_epoch)`). |

### D. Runtime, Tăng tốc & Checkpoint
| Tham số | Kiểu / Giá trị | Mặc định | Mô tả |
| :--- | :--- | :--- | :--- |
| `--num-workers` | `int >= 0` | `2` | Số worker process của `DataLoader`. |
| `--max-batches` | `int > 0` | `None` | Giới hạn số batch mỗi epoch (hữu ích khi test/smoke run). |
| `--seed` | `int` | `42` | Random seed cho PyTorch và `DataLoader`. |
| `--device` | `auto \| cpu \| cuda` | `auto` | Thiết bị thực thi. |
| `--amp` | `flag` | `False` | Bật Automatic Mixed Precision trên CUDA (mặc định `float16` + `GradScaler`). |
| `--bf16` | `flag` | `False` | Dùng `bfloat16` (không cần `GradScaler`) khi bật `--amp`; không truyền cờ này thì mặc định `float16`. |
| `--compile` | `flag` | `False` | Bật `torch.compile(model)` (`mode="default"`) để tăng tốc. Trọng số lưu checkpoint vẫn là `raw_model` sạch (không dính `_orig_mod.`). |
| `--evaluate-test` | `flag` | `False` | Tự động đánh giá tập `test` bằng `best.pt` sau khi train xong và lưu `test.json`. |
| `--resume` | `Path` | `None` | Tiếp tục run cũ (bắt buộc khớp đúng `model_config` và `training_config`; nạp lại cả optimizer/scheduler/scaler/RNG/history). |
| `--init-from` | `Path` | `None` | Nạp `model_state_dict` và nối tiếp `history`, `train_loss_history`, `epoch`, `global_step`, `best` từ checkpoint cũ nhưng cho phép đổi siêu tham số/dataset mới. *(Không dùng chung với `--resume`).* |

---

## 3. Cấu trúc file YAML trong `config/`

Các file `config/*.yaml` chỉ chứa cấu hình kiến trúc model (ví dụ `config/m4.yaml`):
```yaml
name: m4
description: "51 planes (FX v2), MobileNetV2, KRB (Knight-Rook-Bishop) 5x5 kernel"
version: v2
head: wdlp
backbone: mobilenet
kernel: krb
channels: 96
blocks: 6
expansion: 6
```

| Biến thể | `version` (số planes) | `backbone` | `kernel` |
| :--- | :--- | :--- | :--- |
| `config/m1.yaml` | `lc0` (112 planes) | `mobilenet` | `standard` (`3x3`) |
| `config/m2.yaml` | `v2` (51 planes) | `mobilenet` | `standard` (`3x3`) |
| `config/m3.yaml` | `lc0` (112 planes) | `mobilenet` | `krb` (`5x5` custom) |
| `config/m4.yaml` | `v2` (51 planes) | `mobilenet` | `krb` (`5x5` custom) |

---

## 4. Cấu trúc output trong `--dir-output`

```text
<dir-output>/
├── best.pt             # Checkpoint có validation loss tốt nhất (model + optimizer + scheduler + history + RNG)
├── latest.pt           # Checkpoint của lần validation gần nhất (dùng cho --resume / --init-from)
├── model_config.yaml   # Bản sao cấu hình kiến trúc model của run
├── metrics.json        # Toàn bộ lịch sử validation/lr
├── metrics.csv         # Dạng bảng của metrics.json
├── train_loss.json     # Lịch sử training loss chi tiết theo --loss-per-epoch
├── train_loss.csv      # Dạng bảng của train_loss.json
├── loss.png            # Biểu đồ Train Loss vs Validation Loss (có đường nét đứt E1, E2... đánh dấu epoch)
└── test.json           # Kết quả đánh giá tập test (chỉ tạo khi bật --evaluate-test)
```

## Play a local game against a checkpoint

With Flask installed, start the local CPU server from the repository root and open `http://127.0.0.1:8765`.

```bash
python scripts/play.py --checkpoint checkpoints/smoke.best.pt
```

Choose **Trắng** (White) or **Đen** (Black) and press **Chơi** (Play). Drag a piece or click it followed by its destination. The move panel records each turn. ChessNet plays its
highest-scoring legal move according to the supervised policy head.
