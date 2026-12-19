# Checklist trước khi train ChessNet M1–M4

**Pipeline supervised đã chạy qua preprocessing, train, validation, chọn checkpoint và resume trên CPU.** Cấu hình thực nghiệm M1–M4 dùng 10 epochs, batch 256 và cùng bộ trọng số loss. Bước kiểm tra còn lại trên phần cứng đích là pilot CUDA.

## Kết quả đã kiểm tra

- [x] **32/32 test supervised pass** khi chạy từ thư mục PGN thật với `PYTHONPATH` trỏ về `src/`.
- [x] Preprocess 45 ván KingBase vào NPY shards ở thư mục tạm. Cả bốn model đã train và validation hai batch trên CPU. M3 chạy batch 256, lưu latest/best, resume sang epoch 2 và đánh giá best trên split test của dataset thử. Đây là smoke test chức năng.
- [x] CE và top-1/top-5 dùng cùng logits đã mask ở mọi split. Regression test đẩy logit của nước sai luật lên cao và kiểm tra loss, top-1/top-5 cùng gradient. [Loss](src/chessnet/training/losses.py)
- [x] PGN lỗi bị loại trước khi tạo records. Test tích hợp xác nhận ván lỗi sau 10 nửa nước hợp lệ được tính vào `skipped_corrupt`. Pipeline mặc định lấy mẫu reservoir, khử trùng trước khi chia theo ván và lưu legal mask CSR. [Preprocess](src/chessnet/data/preprocess.py)
- [x] Bốn YAML và hướng dẫn cùng dùng `datasets/processed/experiment_30k`. Preprocessing phát hiện thư mục đã chứa split/metadata trước khi ghi shard. Dataset kiểm tra số positions theo metadata khi mở split. [Dataset](src/chessnet/data/dataset.py)
- [x] Checkpoint ghi phiên bản policy objective và fingerprint metadata. Dataset mới nhận ID riêng mỗi lần preprocess. Đã thử resume thành công cùng dataset và xác nhận trainer từ chối resume sau khi đổi ID tại cùng đường dẫn. [Trainer](scripts/train.py)

## Hai paper được áp dụng đến đâu?

| Đối chiếu | Repo hiện tại | Ý nghĩa khi đọc kết quả |
|---|---|---|
| Czech và cộng sự, bảng 3, bảng 5 và phương trình (3). FX có 52 planes, WDLP dự đoán cả kết quả và số nửa nước còn lại. | M2/M4 dùng 51 planes cho cờ tiêu chuẩn vì bỏ cờ hiệu `is960`. Có 8 nước lịch sử, đặc trưng vật chất, quân đang chiếu và hai đầu ra WDL/plies. | Có thể kiểm tra lợi ích của FX trên cùng KingBase. Bảng 12 dùng NAG và hệ số plies 0,002. Repo dùng AdamW, hệ số policy/WDL/plies 0,988/0,010/0,002 và target đã scale/clip. Cần ghi các lựa chọn này khi báo cáo. |
| Mathiot và cộng sự, mục 2.2, 3 và 4.1–4.2. KRB chia kênh thành ba nhóm mã, xe, tượng. | M1/M2 dùng depthwise 3×3. M3/M4 dùng expansion 6, mỗi nhóm KRB học 9 vị trí trên cửa sổ 5×5. PyTorch scatter trọng số rồi gọi convolution 5×5. | Kiểm tra được tác dụng của hình dạng kernel. Tốc độ CUDA tối ưu trong paper cần đo riêng. Paper dùng nhãn phân phối từ MCTS trên T80 và policy 1.858 đầu ra. Repo học nước đi PGN với 4.672 logits. Accuracy và Elo trong paper không phải ngưỡng đạt cho repo. |

Nguồn đối chiếu trực tiếp gồm [Representation Matters for Mastering Chess](2304.14918v2.pdf), [Optimized Kernels in MobileNet Architectures for Computer Chess](Mobilenet_BRK_Chess_ICGA.pdf), [encoder](src/chessnet/encoding/planes.py), [MobileBlock và ChessDepthwise](src/chessnet/models/blocks.py) và [yêu cầu dữ liệu của nhóm](README_DATA.md).

## Trước lượt train chính thức

- [ ] Tạo dataset 30.000 ván theo lệnh trong README. Dùng cùng dataset cho cả bốn model.
- [ ] Chạy pilot M3 trên GPU đích ở batch 256 với precision dự kiến dùng. Trainer ghi tốc độ positions/s và bộ nhớ GPU cấp phát cực đại của PyTorch theo từng pha trong metrics JSON. Máy kiểm tra hiện tại chỉ chạy được CPU. [Lệnh pilot](README.md)

## Khi mục tiêu là sức cờ hoặc self-play

- [ ] Đo latency inference đã warm-up trên cùng thiết bị, precision và batch size. Nếu báo sức cờ, chạy đấu đổi màu theo cặp khai cuộc, cùng giới hạn thời gian và báo số ván cùng độ bất định. Theo dõi nodes/s vì KRB hiện vẫn thực thi phép chập 5×5 dense trong từng kênh.
- [ ] Nối checkpoint M1–M4 vào engine trước khi dùng self-play để đánh giá hoặc fine-tune. Factory hiện mặc định `dummy_resnet`, nhánh `custom` chưa triển khai, codec C++ cố định 51 planes. Với M2/M4 cần adapter cùng kiểm tra parity Python/C++ cho input, policy và dấu value. M1/M3 cần thêm codec lịch sử 112 planes. Nếu fine-tune cả WDLP, bổ sung nhãn plies vào replay và kiểm tra một vòng từ ván hoàn tất đến optimizer step. [Adapter](chess-selfplay/python/model_adapter.py) · [Codec](chess-selfplay/cpp/codec.hpp) · [Replay buffer](chess-selfplay/python/replay_buffer.py)
