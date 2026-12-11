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

Data & Probe Lead viết `src/lab25/geometry.py` (kể cả `wilson_ci`) và Bước 3. Core Pipeline Lead viết `enforce_consistency`, chạy main/overlay, và soạn mục 7 (ca chữ viết tay) của report. Stress Test & QA Lead viết `DEFENDED_SYSTEM_PROMPT` và các mục còn lại của report.

# Cá nhân

INDIVIDUAL — mỗi thành viên tự khai đóng góp và điều đã học.

Mỗi thành viên sao chép mục mẫu bên dưới, đổi tiêu đề thành họ tên không dấu và MSSV của mình, rồi **tự** điền.

## HoVaTen-MSSV

- Vai trò:
- Phần đã làm (file / commit):
- Điều đã hiểu được:
- Khó khăn và cách xử lý:

## NguyenDucNhat-2A202603812

- **Vai trò:** Infra & Sweep Lead.
- **Phần đã làm (file / commit):** Dựng endpoint Qwen3-VL trên Colab T4 qua ngrok, xác nhận self-test HTTP 200; chuẩn bị ba ảnh BYOD; hoàn thiện `find_sweet_spot` trong `src/lab25/sweep.py` (commit `76b7613`, test offline pass); đối chiếu `submission/token_sweep.csv` và viết Mục 3 của `submission/report.md`.
- **Điều đã hiểu được:** Trên ảnh sweep, tăng ngân sách pixel làm tăng visual tokens nhưng không đảm bảo mô hình khoanh đúng vùng hư hại. Sweet spot là mức thấp nhất đã thử mà box còn đạt IoU ≥ 0.5.
- **Khó khăn và cách xử lý:** Các dòng dựng trong Python và các dòng đọc từ CSV có kiểu dữ liệu khác nhau. Mình xử lý cờ `box_survived` dưới cả dạng boolean và chuỗi, rồi chuyển `max_pixels` sang số nguyên trước khi chọn mức nhỏ nhất.
