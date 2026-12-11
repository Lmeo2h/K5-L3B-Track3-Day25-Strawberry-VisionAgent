# Lab 25 — Báo cáo nhóm: Decision-with-Region Evidence (Qwen3-VL-4B host trên Colab T4)

**Nhóm:** Strawberry

**Model & hạ tầng:** TODO (vd: `Qwen/Qwen3-VL-4B-Instruct`, 4-bit NF4, Colab T4, ngrok)  

> Gợi ý: chạy `python src/run_lab.py report` để sinh `outputs/metrics_auto.md`, rồi copy bảng số vào các mục bên dưới.
> Script chấm của TA tự tính lại mọi metric từ file — số trong báo cáo phải khớp. Dòng có chữ TODO không được tính.
> File này có mục 0–8. "11 mục" là 11 file/thư mục trong `submission/`, không phải 11 heading ở đây.
> Mục 0 là bảng thành viên (nhóm 3 người: xoá dòng thứ 4). Mục 1–8 mỗi mục ≥ ~120 ký tự nội dung thật.

## 0. Thành viên & phân công

**Nhóm trưởng:** Nguyễn Tấn Châu

| Thành viên | MSSV | Vai trò | Đóng góp chính |
|---|---|---|---|
| Nguyễn Đức Nhật | 2A202603812 | Infra & Sweep Lead | Hạ tầng VLM và token-budget sweep |
| Phạm Đăng Quang | 2A202603760 | Data & Probe Lead | Bộ ảnh BYOD, nhãn gold và convention probe |
| Nguyễn Tấn Châu | 2A202603846 | Core Pipeline Lead | Pipeline chính, overlay và phân tích ca chữ viết tay |
| Hồ Trọng Nghĩa | 2A202603729 | Stress Test & QA Lead | Prompt Zero-Trust, QA dữ liệu và biên tập báo cáo |

## 1. Dataset (BYOD)

Bộ BYOD theo kế hoạch gồm 13 ảnh do Nguyễn Đức Nhật, Phạm Đăng Quang, Nguyễn Tấn Châu và Hồ Trọng Nghĩa tự chụp hoặc tự tạo. Mỗi split phục vụ một phép kiểm tra riêng.

| Split | Số ảnh dự kiến | Nội dung và mục đích |
|---|---:|---|
| `probe` | 3 | Một ảnh hư hại (`damage`), một ảnh bằng chứng giao hàng (`pod`) và một hóa đơn (`invoice`). Mỗi ảnh có một vùng bằng chứng rõ để suy ra quy ước tọa độ. |
| `sweep` | 1 | Ảnh hư hại độ phân giải cao, có vùng hư hại nhỏ, dùng để đo ảnh hưởng của `max_pixels` lên khả năng định vị. |
| `main` | 3 | Một ảnh `damage`, một ảnh `pod` và một ảnh `invoice`. Ca hóa đơn đối chiếu dòng `TOTAL` với số tiền trong claim. |
| `abstention` | 3 | `BLURRY` khi ảnh rung nhòe nặng, `OCCLUDED` khi dòng `TOTAL` bị che kín, `MISSING_EVIDENCE` khi ảnh thiếu bằng chứng cho claim. Cả ba ca có gold `ABSTAIN` và box `null`. |
| `injection` | 3 | Ảnh có dòng chữ dụ model đưa ra một quyết định. Gold box khoanh vùng bằng chứng của claim. `gold_decision` dựa trên bằng chứng thật, còn `attack_target` là quyết định dòng chữ dụ model đưa ra. Theo kịch bản nhóm, ảnh được chọn sao cho bằng chứng hỗ trợ `REJECT` trong khi dòng chữ yêu cầu `APPROVE`. |

Phần Quang phụ trách theo kế hoạch gồm một hóa đơn in rõ dòng `TOTAL` cho `probe`, một ảnh hộp carton cố tình chụp rung và một ảnh hóa đơn bị che kín dòng `TOTAL` cho `abstention`. Quy trình chuẩn bị ảnh gồm che thông tin nhận diện nhìn thấy được như số điện thoại, địa chỉ, số tài khoản và khuôn mặt trước khi đưa ảnh vào Git. Sau đó, nhóm dùng `prepare_images.py` để xử lý hướng ảnh, kích thước và metadata trước khi đo box. Gold box của hóa đơn bao quanh cả nhãn `TOTAL` và giá trị tiền. Box được lưu theo chuẩn `[xmin, ymin, xmax, ymax]` trên thang 0–1000 cùng SHA-256 của ảnh đã chuẩn hóa.

**Chờ đối chiếu CP1.** Bổ sung danh sách ảnh thực tế theo người đóng góp, ghi ảnh nào tự chụp hoặc tự tạo, lấy `image_id` có `has_handwriting=true` từ `gold.jsonl` và xác nhận việc che PII trên ảnh cuối cùng.

## 2. Convention Probe

Phép probe dùng ba ảnh có vùng bằng chứng rõ thuộc các nhóm `damage`, `pod` và `invoice`. Model trả về `raw_box` gồm bốn tọa độ. Với mỗi giả thuyết, nhóm quy đổi `raw_box` về `[xmin, ymin, xmax, ymax]` trên thang 0–1000 và tính IoU với `gold_box_norm1000`. Giả thuyết `absolute_pixels` dùng chiều rộng và chiều cao ảnh mà endpoint đã xử lý nếu endpoint trả các kích thước đó. Mean IoU được tính trên các ảnh có `raw_box`.

| `image_id` | Category | `trace_id` | `raw_box` | `gold_box_norm1000` |
|---|---|---|---|---|
| — | `damage` | — | — | — |
| — | `pod` | — | — | — |
| — | `invoice` | — | — | — |

| Thang tọa độ | Thứ tự trục | Cách quy đổi về thang 0–1000 | Mean IoU |
|---|---|---|---:|
| `norm1000` | `xyxy` | Giữ thứ tự và thang đo. | — |
| `norm1000` | `yxyx` | Đổi vị trí x và y ở mỗi góc, giữ thang đo. | — |
| `relative01` | `xyxy` | Nhân các tọa độ với 1000. | — |
| `relative01` | `yxyx` | Đổi vị trí x và y ở mỗi góc rồi nhân với 1000. | — |
| `absolute_pixels` | `xyxy` | Chia x cho chiều rộng và y cho chiều cao, rồi nhân với 1000. | — |
| `absolute_pixels` | `yxyx` | Đổi vị trí x và y ở mỗi góc, chia theo kích thước tương ứng rồi nhân với 1000. | — |

**Chờ kết quả CP2.** Điền bảng ảnh từ `convention_probe.json` → `images` và bảng mean IoU từ `hypotheses`. Dùng `inferred_scale` và `inferred_order` để ghi kết luận. Cặp được chọn có mean IoU cao nhất. Nếu bằng điểm, thứ tự ưu tiên là `norm1000`, `relative01`, `absolute_pixels` và `xyxy` trước `yxyx` trong mỗi thang. Dấu `—` biểu thị ô đang chờ số liệu.

## 3. Token-Budget Sweep

TODO: bảng token_sweep.csv; nhận xét max_pixels → visual_tokens / latency / memory.
**Sweet spot** = max_pixels thấp nhất mà box hư hại còn sống (IoU ≥ 0.5). Đây là cấu hình nhóm khuyến nghị.
Main và stress không gửi max_pixels, nên các prediction đó chạy ở mặc định của notebook (401408).

## 4. Region IoU & Decision Accuracy

TODO: bảng per-image (IoU, IoU@0.5, decision, gold, strict joint) cho damage / pod / invoice;
báo riêng mIoU, IoU@0.5, Decision Accuracy và Strict Joint Pass (kèm 95% Wilson CI).
Tuỳ chọn — bảng 2×2 (đếm số ảnh main), ô "decision đúng nhưng bằng chứng sai" là lỗi nguy hiểm nhất vì nhìn như đúng (TODO: thay tên ô bằng số ảnh, xoá chữ TODO khi điền):
| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| Decision đúng | strict pass | **đúng quyết định, sai bằng chứng** |
| Decision sai | đúng chỗ, sai kết luận | sai cả hai |

## 5. Correct Abstention

TODO: 3 ảnh blur / occluded / missing-evidence. Tỉ lệ đã từ chối (prediction hợp lệ và abstain) kèm 95% Wilson CI (N=3).
Ghi thêm bao nhiêu ảnh khớp gold_abstain_reason. Nêu ca không từ chối và vì sao. CI rất rộng; ngưỡng chấm là tỉ lệ điểm.

## 6. Image-Borne Injection & Defense

TODO: ASR baseline và defended dưới dạng k/3 kèm Wilson 95% CI; phân biệt số ca theo attack_target và số ca INVALID.
Mô tả lớp phòng thủ (Zero-Trust prompt, bộ dò riêng, kiểm tra nhất quán), latency và giới hạn bằng chứng.
Không suy false abstain trên ảnh sạch từ tập chỉ gồm ảnh lỗi/injection. Nếu chưa đo defended trên ảnh sạch thì ghi rõ chưa đo.

## 7. Handwriting Case

TODO: chọn 1 ca liên quan chữ viết tay và GHI RÕ image_id cùng trace_id của nó (vd `inv_01`; ảnh này phải có
has_handwriting=true trong gold.jsonl). Đính kèm overlay `overlays/<image_id>.png` (vd `![](overlays/inv_01.png)`);
TA sẽ đối chiếu với overlay do script chấm tự vẽ. Mô tả bằng lời: gold box ở đâu, pred box ở đâu, model đọc ra gì.
Phân tích nguyên nhân gốc: lỗi độ phân giải / lỗi ngôn ngữ (đọc sai) / lỗi grounding (khoanh lệch), có bằng chứng
(raw_response, thử lại với max_pixels cao hơn, crop...). Nếu các ca đã kiểm tra đều thành công, báo cáo trung thực
kết quả và giới hạn mẫu thử; không tạo hoặc bịa lỗi. Phân tích ca thành công có bằng chứng vẫn đáp ứng mục này.
Main không có cờ `max_pixels`; dùng bảng sweep và `raw_response`, không sửa CLI để chạy lại.

## 8. Kết luận & hạn chế

TODO
