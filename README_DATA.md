# Data Pipeline – Update Requirements

## 1. Mục tiêu

Cập nhật data pipeline để hỗ trợ thực nghiệm so sánh bốn mô hình MobileNet với hai phương pháp biểu diễn đầu vào và hai loại convolution kernel.

| Model | Input planes | Kernel |
|---|---:|---|
| M1 | 112 | Standard 3×3 |
| M2 | 51 | Standard 3×3 |
| M3 | 112 | Custom KRB 5×5 |
| M4 | 51 | Custom KRB 5×5 |

Cả bốn model sử dụng cùng tập dữ liệu, policy mapping và phương pháp tạo nhãn WDLP.

## 2. Input representation

### 2.1. Lc0 – 112 planes

- Bổ sung hoặc kiểm tra lại encoder 112 planes theo biểu diễn đầu vào của Lc0.
- Lưu đầy đủ lịch sử trạng thái bàn cờ cần thiết cho encoder.
- Kiểm tra thứ tự các planes, hướng bàn cờ và góc nhìn của bên đến lượt đi.
- Đối chiếu với implementation hoặc tài liệu chính thức của Lc0.
- Output shape: `(112, 8, 8)`.

### 2.2. FX – 51 planes

Sử dụng biểu diễn đặc trưng mở rộng từ bài báo *Representation Matters for Mastering Chess: Improved Feature Representation in AlphaZero Outperforms Switching to Transformers*.

- Loại bỏ plane `is960` vì chỉ nghiên cứu cờ vua tiêu chuẩn.
- Giữ nguyên các đặc trưng còn lại của FX representation.
- Kiểm tra thứ tự planes và phương pháp chuẩn hóa.
- Output shape: `(51, 8, 8)`.

Hai encoder phải biểu diễn cùng một thế cờ và sử dụng quy ước tọa độ nhất quán với policy mapping.

## 3. Output labels

### 3.1. Policy target

Sử dụng AlphaZero policy mapping gồm 4672 nước đi biểu diễn được.

- Mỗi sample lưu index của nước đi thực tế trong PGN.
- Policy index nằm trong khoảng từ 0 đến 4671.
- Kiểu dữ liệu khi đưa vào Cross Entropy: `torch.long`.
- Không cần lưu vector one-hot 4672 chiều.

Quy ước mapping:

`policy_index = square_index × 73 + move_plane`

Cần kiểm tra mapping tương thích với thứ tự flatten của Policy Head.

### 3.2. WDL target

Nhãn được xác định từ kết quả cuối cùng của ván cờ, theo góc nhìn của bên đến lượt đi tại mỗi thế cờ.

| Class | Ý nghĩa |
|---:|---|
| 0 | Loss |
| 1 | Draw |
| 2 | Win |

Ví dụ, ván cờ có kết quả `1-0`:

- Thế cờ đến lượt Trắng: label = 2.
- Thế cờ đến lượt Đen: label = 0.

Ván cờ có kết quả `1/2-1/2`: label = 1 cho cả hai bên.

Loại bỏ các ván chưa có kết quả hợp lệ.

### 3.3. Plies target

Dự đoán số nửa nước đi còn lại cho đến khi ván cờ kết thúc.

Công thức:

`plies_left = total_plies - current_ply`

Trong đó `current_ply` là số nửa nước đã thực hiện tính từ đầu ván.

Ví dụ, ván cờ có 80 plies và thế cờ hiện tại xuất hiện sau 30 plies:

`plies_left = 80 - 30 = 50`

Lưu giá trị gốc dưới dạng số nguyên. Khi đưa vào model, chuẩn hóa theo cấu hình training.

Cần thống nhất với thành viên phụ trách training về hệ số chuẩn hóa và clipping. Cấu hình hiện được đề xuất là chia cho 100 và giới hạn tối đa ở 2.0.

## 4. Legal move mask

Bổ sung legal move mask cho từng thế cờ để hỗ trợ masked policy loss.

- Shape khi đưa vào model: `(4672,)`.
- `True`: nước đi hợp lệ.
- `False`: nước đi không hợp lệ.
- Policy target phải luôn thuộc tập nước đi hợp lệ.
- Kiểm tra nhập thành, bắt tốt qua đường và phong cấp.

Không nên lưu mask dưới dạng vector float32 vì tốn dung lượng.

Có thể sử dụng bit-packed mask hoặc danh sách index các nước đi hợp lệ, sau đó giải mã khi load batch.

## 5. Dataset preprocessing

### 5.1. Nguồn dữ liệu

- Sử dụng các ván cờ tiêu chuẩn.
- Ưu tiên classical games.
- Loại bỏ rapid, blitz và bullet theo tiêu chí lọc đã thống nhất.
- Loại bỏ Chess960, PGN lỗi và các ván không có kết quả hợp lệ.

### 5.2. Sampling

- Không chỉ lấy các ván hợp lệ đầu tiên trong từng file PGN.
- Sử dụng random sampling hoặc reservoir sampling với random seed cố định.
- Duy trì tiêu chí cân bằng ECO nếu tiếp tục sử dụng cách chia theo nhóm khai cuộc.
- Ghi nhận số lượng ván và số lượng positions sau khi lọc.

### 5.3. Train / Validation / Test

Chia dữ liệu theo ván cờ, không chia ngẫu nhiên theo từng position.

Các positions thuộc cùng một ván phải nằm trong cùng một tập dữ liệu.

Kiểm tra các ván trùng lặp trước khi chia tập để hạn chế data leakage.

Cả bốn model phải sử dụng cùng:

- Danh sách ván cờ.
- Danh sách positions.
- Train/validation/test split.
- Policy, WDL và plies labels.

Không tạo dataset bằng cách sampling độc lập cho từng model.

## 6. Storage và DataLoader

Mục tiêu là giảm CPU bottleneck khi training trên Google Colab với NVIDIA T4.

### Yêu cầu

- Hỗ trợ NPY shards.
- Hỗ trợ memory mapping bằng `numpy.load(..., mmap_mode="r")`.
- Không load toàn bộ dataset vào RAM.
- Không parse lại PGN trong training loop.
- Hạn chế việc encode lại bàn cờ ở mỗi epoch.
- Sử dụng định dạng lưu trữ nhỏ gọn.
- Chỉ chuyển dữ liệu sang floating point khi cần thiết.

Có thể lưu hai bộ input tensors tương ứng với 112 và 51 planes, nhưng phải dùng chung sample IDs và labels.

Cân nhắc dung lượng lưu trữ trước khi quyết định lưu dense tensors, bitboards hoặc dữ liệu nén.

### Dataset output contract

Mỗi sample khi đưa vào training pipeline cần cung cấp các thành phần sau:

| Thành phần | Shape | Dtype khi training |
|---|---|---|
| Input | `(112, 8, 8)` hoặc `(51, 8, 8)` | float32 |
| Policy target | Scalar | int64 |
| WDL target | Scalar | int64 |
| Plies target | Scalar | float32 |
| Legal mask | `(4672,)` | bool |

Tên field và thứ tự trả về phải được thống nhất với training pipeline hiện tại.

## 7. Dataset metadata

Mỗi dataset cần có metadata ghi nhận:

- Dataset version.
- Input representation.
- Số lượng games và positions.
- Số lượng samples của từng split.
- Phân bố WDL labels.
- Random seed.
- Tiêu chí lọc PGN.
- Phương pháp sampling.
- Phương pháp chuẩn hóa plies.
- Storage format và shard size.
- Policy mapping version.

Metadata được lưu dưới dạng JSON hoặc YAML.

## 8. Cấu trúc thư mục đề xuất

```text
datasets/
├── raw/
│   └── pgn/
└── processed/
    └── experiment_30k/
        ├── metadata.json
        ├── train/
        ├── val/
        └── test/

src/chessnet/
├── encoding/
│   ├── planes.py
│   └── policy_map.py
└── data/
    ├── preprocess.py
    ├── storage.py
    └── dataset.py

scripts/
└── preprocess.py

tests/
├── test_planes.py
├── test_policy_map.py
└── test_preprocess_and_dataset.py
```

Không lưu checkpoint hoặc kết quả training trong thư mục datasets.

## 9. Testing checklist

- [ ] Encoder 112 planes đúng shape và thứ tự planes.
- [ ] Encoder FX 51 planes không chứa `is960`.
- [ ] Hai encoder sử dụng cùng quy ước tọa độ bàn cờ.
- [ ] Policy mapping encode/decode chính xác.
- [ ] Policy target luôn là nước đi hợp lệ.
- [ ] WDL label đúng theo side-to-move.
- [ ] Plies label được tính chính xác.
- [ ] Legal move mask chính xác.
- [ ] Không có game leakage giữa các tập dữ liệu.
- [ ] Không có sai lệch sample IDs giữa hai input representations.
- [ ] Storage round-trip không làm mất thông tin.
- [ ] DataLoader hoạt động với cả hai input representations.
- [ ] NPY shards hỗ trợ memory mapping.
- [ ] Chạy thử forward và backward với cả bốn model.
- [ ] Ghi nhận dung lượng dataset và tốc độ DataLoader.

## 10. Phạm vi công việc

Thành viên phụ trách data tập trung vào:

- Input encoding.
- Policy mapping.
- Label generation.
- PGN preprocessing.
- Dataset storage.
- DataLoader.
- Unit tests và data validation.

Không thay đổi kiến trúc MobileNet, custom kernel, Policy Head, WDL Head, Plies Head hoặc optimizer.

## 11. Deliverables

- Source code data pipeline đã cập nhật.
- Unit tests và kết quả kiểm thử.
- Dataset mẫu để chạy smoke test.
- Metadata và thống kê dataset.
- Hướng dẫn preprocessing.
- Hướng dẫn sử dụng dataset trong training pipeline.
- Thống kê dung lượng và tốc độ đọc dữ liệu.

Chạy thử trên dataset nhỏ trước khi preprocessing toàn bộ 30.000 ván cờ.

## 12. References

1. Representation Matters for Mastering Chess: Improved Feature Representation in AlphaZero Outperforms Switching to Transformers.
2. Optimized Kernels in MobileNet Architectures for Computer Chess.
3. AlphaZero – policy representation.
4. Leela Chess Zero – input representation.