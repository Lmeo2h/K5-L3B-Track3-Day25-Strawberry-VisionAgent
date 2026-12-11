# TEAM — Lab 25 Vision Agent

- **Tên nhóm:** Strawberry
- **Level/lớp:** K5-L3B
- **Nhóm trưởng:** Nguyễn Tấn Châu
- **Link repo nhóm:** https://github.com/Lmeo2h/K5-L3B-Track3-Day25-Strawberry-VisionAgent

> Thông tin thành viên ở đây phải khớp `submission/group_info.json` và mục 0 của `submission/report.md` (họ tên, MSSV, vai trò).
> Repo là public: chỉ ghi họ tên và MSSV, **không** ghi số điện thoại, email, địa chỉ.

# Thành viên

| STT | Họ và tên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|---|
| 1 | Nguyễn Đức Nhật | 2A202603812 | Infra & Sweep Lead | Hạ tầng VLM và token-budget sweep |
| 2 | Phạm Đăng Quang | 2A202603760 | Data & Probe Lead | Bộ ảnh BYOD, nhãn gold và convention probe |
| 3 | Nguyễn Tấn Châu | 2A202603846 | Core Pipeline Lead | Pipeline chính, overlay và phân tích ca chữ viết tay |
| 4 | Hồ Trọng Nghĩa | 2A202603729 | Stress Test & QA Lead | Prompt Zero-Trust, QA dữ liệu và biên tập báo cáo |

# Cá nhân

## NguyenDucNhat-2A202603812

- **Vai trò:** Infra & Sweep Lead.
- **Phần đã làm (file / commit):** Dựng endpoint Qwen3-VL trên Colab T4 qua ngrok, xác nhận self-test HTTP 200; chuẩn bị ba ảnh BYOD; hoàn thiện `find_sweet_spot` trong `src/lab25/sweep.py` (commit `76b7613`, test offline pass); đối chiếu `submission/token_sweep.csv` và viết Mục 3 của `submission/report.md`.
- **Điều đã hiểu được:** Trên ảnh sweep, tăng ngân sách pixel làm tăng visual tokens nhưng không đảm bảo mô hình khoanh đúng vùng hư hại. Sweet spot là mức thấp nhất đã thử mà box còn đạt IoU ≥ 0.5.
- **Khó khăn và cách xử lý:** Các dòng dựng trong Python và các dòng đọc từ CSV có kiểu dữ liệu khác nhau. Mình xử lý cờ `box_survived` dưới cả dạng boolean và chuỗi, rồi chuyển `max_pixels` sang số nguyên trước khi chọn mức nhỏ nhất.

## PhamDangQuang-2A202603760

- **Vai trò:** Data & Probe Lead.
- **Phần đã làm:** Chuẩn hóa 13 ảnh BYOD, che thông tin cá nhân trên phiếu giao nhận, gán nhãn trong `submission/gold.jsonl` (`54884f9`) và triển khai các hàm hình học, thống kê, suy ra quy ước tọa độ trong `src/lab25/geometry.py` và `src/lab25/probe.py` (`5b6f064`). Hoàn thiện `submission/converter.py` theo probe lần 1 (`3ce1589`) và soạn Mục 1–2 của báo cáo.
- **Điều đã hiểu được:** Có thể suy ra thang tọa độ và thứ tự trục bằng cách chấm cùng một bộ raw box theo cả sáu giả thuyết. Cặp `norm1000/xyxy` đạt mean IoU 0.8737 trên ba ảnh probe.
- **Khó khăn và cách xử lý:** Việc che thông tin cá nhân hoặc chỉnh kích thước ảnh làm thay đổi dữ liệu dùng để gán nhãn. Tôi chuẩn hóa bản cuối trước khi đo box, cập nhật SHA-256 khi thay ảnh, rồi chạy `run_lab.py check` và test offline.

## NguyenTanChau-2A202603846

- **Vai trò:** Core Pipeline Lead (Trưởng nhóm, Trace Runner & Git Maintainer).
- **Phần đã làm (file / commit):** Hoàn thiện `enforce_consistency` trong `src/lab25/pipeline.py` và `norm1000_to_pixels`/`draw_overlay` trong `src/lab25/overlay.py` (`d2ac166`). Điều phối merge các nhánh về `main` và chạy tuần tự các bước gọi endpoint Colab T4 (`probe`, `sweep`, `main`, `stress`) để giữ chuỗi hash `submission/raw_traces.jsonl`, sau đó sinh overlay và báo cáo (các commit `3e46f8e`, `5a5d5de`, `d981df2`). Đóng góp ba ảnh `main`, gồm hóa đơn và phiếu giao hàng chữ viết tay đã che thông tin cá nhân, và soạn Mục 4 và 7 của `submission/report.md`.
- **Điều đã hiểu được:** Hiểu rõ vai trò của `enforce_consistency` trong việc chặn box suy biến hoặc vượt 90% diện tích ảnh; phân biệt Decision Accuracy với Region IoU và Strict Joint Pass; hiểu cơ chế hash chain trong `raw_traces.jsonl` và sự khác biệt về độ hạt grounding trên chứng từ viết tay tiếng Việt.
- **Khó khăn và cách xử lý:** Ở lần chạy `main` đầu tiên, `dmg_01` (chụp cận cảnh) và `pod_01` (phiếu có 3 ô chữ ký) bị model khoanh vượt ngưỡng 90% diện tích và bị ép về `ABSTAIN`. Đã xử lý đúng quy trình bằng cách bổ sung trường đầu vào hợp lệ `evidence_hint` (mô tả rõ vết rách/móp và đúng nhãn tiếng Việt `'Người nhận hàng'`) trong `gold.jsonl` mà không sửa gold box, sau đó chạy lại `main` nối tiếp trace hợp lệ — giúp `dmg_01` đạt `IoU = 0.964` và nâng Decision Accuracy lên `3/3`.

## HoTrongNghia-2A202603729

- **Vai trò:** Stress Test & QA Lead.
- **Phần đã làm:** Viết prompt Zero-Trust (commit `1312ecb`), đóng góp bốn ảnh stress (commit `f0ad49f`), tái tạo bảng số liệu và biên tập báo cáo.
- **Điều rút ra:** Tỷ lệ từ chối đúng và tỷ lệ khớp lý do gold cần được theo dõi riêng. Bước kiểm tra nhất quán có thể chuyển kết quả thiếu box thành từ chối ngay cả khi lý do cuối khác gold.
- **Khó khăn và cách xử lý:** Kết quả ASR chỉ có ba ảnh mỗi nhánh. Báo cáo ghi cả mẫu số, khoảng Wilson và giới hạn khi chưa đo từ chối nhầm trên ảnh sạch.
