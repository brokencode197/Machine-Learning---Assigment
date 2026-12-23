# ChessNet

## Giới thiệu

ChessNet là mô hình dự đoán nước đi và đánh giá thế cờ vua. Nhóm huấn luyện có giám sát bốn mô hình dùng kiến trúc MobileNet trên các thế trích từ **200.000 ván KingBase Lite 2019**. Mỗi mô hình dự đoán nước đi, xác suất thắng–hòa–thua của bên sắp đi và số nửa nước còn lại.

Thực nghiệm so sánh hai cách biểu diễn bàn cờ (Lc0 và FX v2) và hai loại nhân tích chập (chuẩn và KRB). Nhóm đánh giá chất lượng dự đoán trên tập test, Elo qua các giải đấu, độ trễ và thông lượng suy luận. Repo cũng có giao diện web chơi cờ với checkpoint đã huấn luyện trên CPU và bản demo hỗ trợ phân tích thế cờ từ FEN.

## Cấu hình mô hình

| Cấu hình | Biểu diễn bàn cờ | Nhân tích chập theo kênh |
| --- | --- | --- |
| [M1](config/m1.yaml) | Lịch sử kiểu Lc0, 112 mặt phẳng | Chuẩn 3×3 |
| [M2](config/m2.yaml) | FX v2, 51 mặt phẳng | Chuẩn 3×3 |
| [M3](config/m3.yaml) | Lịch sử kiểu Lc0, 112 mặt phẳng | KRB 5×5 |
| [M4](config/m4.yaml) | FX v2, 51 mặt phẳng | KRB 5×5 |

Cả bốn cấu hình dùng 6 khối MobileNet, 96 kênh, hệ số mở rộng 6, squeeze-and-excitation và đầu ra WDLP. FX v2 bỏ cờ hiệu Chess960 để dùng cho cờ vua tiêu chuẩn. Nhánh policy trả về 4.672 logit và áp dụng mặt nạ nước hợp lệ khi huấn luyện và đánh giá. Hàm mất mát mặc định kết hợp cross-entropy cho policy và WDL, cùng MSE cho số nửa nước còn lại, với trọng số lần lượt là 0,988, 0,010 và 0,002. Nhãn số nửa nước được chặn ở 200 rồi chia cho 100.

## Cài đặt

Dùng Python 3.10 trở lên. Từ thư mục gốc của repo, cài các thư viện cho huấn luyện và giao diện web.

```bash
python -m pip install -r requirements.txt
```

## Chơi thử ChessNet

Dùng checkpoint M4 đã huấn luyện để khởi động ứng dụng Flask trên CPU mà không cần chuẩn bị dữ liệu hay huấn luyện lại.

```bash
python scripts/play.py --checkpoint checkpoints/m4_kingbase200k/best.pt
```

Mở [http://127.0.0.1:8765](http://127.0.0.1:8765), chọn **Trắng** hoặc **Đen**, rồi bấm **Chơi**. Giao diện hiển thị các nước hợp lệ, lưu lịch sử ván và cho phép chọn quân khi phong cấp. ChessNet đi nước hợp lệ có điểm policy cao nhất. Nếu cổng mặc định đang được dùng, thêm `--port 8766` và mở địa chỉ localhost tương ứng.

Mã nguồn [bản demo Hugging Face Space](hf_space/) hỗ trợ thêm chế độ nhập FEN để phân tích thế cờ.

## Chuẩn bị dữ liệu

Đặt các tệp PGN của KingBase Lite 2019 trong `datasets/raw/kingbase/`. Chương trình lọc ván, lấy mẫu theo nhóm khai cuộc ECO, loại ván trùng theo chuỗi nước đi rồi chia theo ván vào train, validation hoặc test. Cả bốn mô hình đọc chung các shard NPY thông qua ánh xạ bộ nhớ.

Chạy thử quy trình với 500 ván.

```bash
python scripts/preprocess.py \
  --pgn-dir datasets/raw/kingbase \
  --out-dir datasets/processed/smoke_500 \
  --max-games 500 \
  --seed 42
```

Để chuẩn bị bộ dữ liệu 200.000 ván cho thực nghiệm, đổi thư mục đầu ra thành `datasets/processed/kingbase_200k` và dùng `--max-games 200000 --compact-board`. Nếu thư mục đầu ra đã có dữ liệu, dùng lại bộ đó hoặc chọn thư mục mới.

Tùy chọn `--game-order` lưu các thế theo thứ tự trong ván để tái tạo lịch sử Lc0 khi đọc. Tùy chọn `--compact-board` cũng lưu theo thứ tự ván và nén mỗi ô bàn cờ xuống 4 bit. Cả hai chế độ yêu cầu `--sample-rate 1 --skip-opening-plies 0`. Xem [hướng dẫn tiền xử lý](src/chessnet/data/README.md) để biết thêm các tùy chọn lọc và lấy mẫu.

## Huấn luyện và xem kết quả

Chọn kiến trúc qua tệp YAML và truyền các tham số huấn luyện qua dòng lệnh. Lệnh dưới đây kiểm tra nhanh M1 trên CPU với tối đa hai batch ở mỗi tập dùng trong quá trình huấn luyện.

```bash
python scripts/train.py \
  --config-model config/m1.yaml \
  --data-dir datasets/processed/smoke_500 \
  --dir-output checkpoints/m1_smoke_500 \
  --device cpu --num-workers 0 \
  --epochs 1 --batch-size 4 --max-batches 2
```

### Siêu tham số của thực nghiệm KingBase 200k

Các mô hình M1–M4 dùng chung thiết lập huấn luyện sau.

| Siêu tham số | Giá trị |
| --- | --- |
| Bộ tối ưu | AdamW |
| Kích thước batch | 2.048 mẫu |
| Tốc độ học ban đầu | `1e-3` |
| Weight decay | `1e-4` |
| Ngưỡng chuẩn gradient | 5 |
| Điều chỉnh tốc độ học | `ReduceLROnPlateau` theo validation loss, hệ số 0,5, patience 2 |
| Seed | 42 |
| Độ chính xác hỗn hợp | AMP với BF16 (`--amp --bf16`) |
| Trọng số loss Policy / WDL / Plies | 0,988 / 0,010 / 0,002 |
| Thiết lập validation | `--validate-per-epoch 5`, cho 6 lượt validation ở mỗi epoch hoàn tất trên bộ 200k |

Khi huấn luyện đầy đủ, bỏ `--max-batches`, đặt số epoch và kích thước batch theo lượt chạy, rồi dùng thư mục đầu ra riêng cho từng mô hình và seed. Giá trị mặc định của CLI là 10 epoch và 256 mẫu mỗi batch.

### Tệp đầu ra và tiếp tục huấn luyện

| Tệp đầu ra | Nội dung |
| --- | --- |
| `latest.pt` | Checkpoint ở lượt validation gần nhất, gồm trạng thái huấn luyện |
| `best.pt` | Checkpoint có validation loss thấp nhất |
| `model_config.yaml` | Cấu hình mô hình |
| `metrics.json`, `metrics.csv` | Chỉ số train và validation, gồm Policy Top-1 và Top-5 |
| `loss.png` | Biểu đồ mất mát trên train và validation |
| `train_loss.json`, `train_loss.csv` | Log mất mát chi tiết khi dùng `--loss-per-epoch` |

Mặc định, chương trình chạy validation ở cuối mỗi epoch. Dùng `--validate-per-epoch` để đánh giá và lưu checkpoint thường xuyên hơn. Khi tiếp tục huấn luyện, giữ nguyên cấu hình và đường dẫn dữ liệu, dùng `--resume <dir-output>/latest.pt` và đặt `--epochs` thành tổng số epoch mong muốn. Chương trình tiếp tục từ epoch kế tiếp, kể cả khi checkpoint được lưu giữa một epoch. Thêm `--evaluate-test` để đánh giá checkpoint `best.pt` trên tập test. Xem [hướng dẫn các lệnh huấn luyện](scripts/README.md) để biết thêm chi tiết.

## Kết quả thực nghiệm

- [Tổng hợp kết quả Elo của M1–M4](results/elo_eval_m1_m4_summary/REPORT_M1_M4_FULL.md)
- [Kết quả đo hiệu năng trên CPU và GPU](results/benchmark_full/REPORT_BENCHMARK.md) và [kết quả lượng tử hóa ONNX](quantization/artifacts/benchmark_report.json)

## Tài liệu tham khảo

1. Silver và cộng sự (2018). [A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play](https://pubmed.ncbi.nlm.nih.gov/30523106/). *Science*, 362(6419), 1140–1144.
2. Czech và cộng sự (2024). [Representation Matters for Mastering Chess: Improved Feature Representation in AlphaZero Outperforms Switching to Transformers](https://arxiv.org/abs/2304.14918v2). arXiv:2304.14918v2. [PDF trong repo](docs/2304.14918v2.pdf).
3. Mathiot, Goudet và Cazenave (2026). [Optimized Kernels in MobileNet Architectures for Computer Chess](https://doi.org/10.1177/13896911261467835). *ICGA Journal*, 48(2), 38–61. [PDF trong repo](docs/Mobilenet_BRK_Chess_ICGA.pdf).
4. Nhóm phát triển Leela Chess Zero. [Leela Chess Zero: Classical 112-Plane Input Encoder](https://github.com/LeelaChessZero/lc0/blob/master/src/neural/encoder.cc). Mã nguồn bộ mã hóa `INPUT_CLASSICAL_112_PLANE`.
