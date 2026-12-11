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

## NguyenTanChau-2A202603846

- **Vai trò:** Core Pipeline Lead (Trưởng nhóm, Trace Runner & Git Maintainer).
- **Phần đã làm (file / commit):** Hoàn thiện `enforce_consistency` trong `src/lab25/pipeline.py` và `norm1000_to_pixels`/`draw_overlay` trong `src/lab25/overlay.py` (`d2ac166`); điều phối merge các nhánh thành viên về `main`; độc quyền chạy tuần tự toàn bộ chuỗi gọi endpoint trên Colab T4 (`probe` lần 1 & 2, `sweep`, `main`, `stress`, `overlays`, `report` tại các commit `3e46f8e`, `5a5d5de`, `d981df2`) để bảo toàn hash chain `submission/raw_traces.jsonl`; đóng góp 3 ảnh `main` (gồm hóa đơn và phiếu giao hàng chữ viết tay đã che PII) và soạn Mục 4, Mục 7 của `submission/report.md`.
- **Điều đã hiểu được:** Hiểu rõ vai trò của `enforce_consistency` trong việc chặn box suy biến hoặc vượt 90% diện tích ảnh; phân biệt Decision Accuracy với Region IoU và Strict Joint Pass; hiểu cơ chế hash chain trong `raw_traces.jsonl` và sự khác biệt về độ hạt grounding trên chứng từ viết tay tiếng Việt.
- **Khó khăn và cách xử lý:** Ở lần chạy `main` đầu tiên, `dmg_01` (chụp cận cảnh) và `pod_01` (phiếu có 3 ô chữ ký) bị model khoanh vượt ngưỡng 90% diện tích và bị ép về `ABSTAIN`. Đã xử lý đúng quy trình bằng cách bổ sung trường đầu vào hợp lệ `evidence_hint` (mô tả rõ vết rách/móp và đúng nhãn tiếng Việt `'Người nhận hàng'`) trong `gold.jsonl` mà không sửa gold box, sau đó chạy lại `main` nối tiếp trace hợp lệ — giúp `dmg_01` đạt `IoU = 0.964` và nâng Decision Accuracy lên `3/3`.
