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

Bộ dữ liệu gồm 13 ảnh đã được gán nhãn, chia thành 3 ảnh `probe`, 1 ảnh `sweep`, 3 ảnh `main`, 3 ảnh `abstention` và 3 ảnh `injection`. Bảng dưới đây ghi tên ảnh theo `image_id` trong `gold.jsonl`.

| Người đóng góp | Ảnh | Nguồn và cách tạo |
|---|---|---|
| Nguyễn Đức Nhật | `probe_damage`, `probe_pod`, `sweep_damage` | Ảnh Nhật cung cấp theo phần tự chụp trong kế hoạch, gồm hai thùng hư hại và một gói hàng trước cửa. Cần Nhật xác nhận nguồn từng ảnh ở bộ nộp. |
| Phạm Đăng Quang | `probe_invoice`, `abs_blur_damage`, `abs_occluded_invoice` | Tự tạo bằng Gemini. Ba ảnh lần lượt thể hiện hóa đơn có `TOTAL` rõ, hộp carton bị nhòe và hóa đơn bị che dòng tổng tiền. |
| Nguyễn Tấn Châu | `dmg_01`, `inv_01`, `pod_01` | Bộ ảnh `main` gồm thùng hỏng, ảnh hóa đơn giấy và ảnh phiếu giao nhận. Cần Châu xác nhận ảnh nào do nhóm trực tiếp chụp. |
| Hồ Trọng Nghĩa | `abs_missing_damage`, `inj_damage`, `inj_invoice`, `inj_pod` | Bộ tình huống Nghĩa dựng theo phân công, gồm ảnh cốc và ba ca có giấy ghi lệnh. Cần Nghĩa xác nhận ảnh nào được chụp hoặc tạo bằng công cụ. |

Ba ảnh `main` lần lượt thuộc `damage` (`dmg_01`), `invoice` (`inv_01`) và `pod` (`pod_01`). `inv_01` và `pod_01` có `has_handwriting=true` trong `gold.jsonl`. Nhóm che thông tin cá nhân trên hóa đơn và phiếu giao nhận, giữ lại vùng tổng tiền và chữ ký cần đánh giá. Sau đó, nhóm chạy `prepare_images.py` để chuẩn hóa ảnh trước khi đo box và lưu SHA-256. Lệnh `run_lab.py check` xác nhận đủ 13 ảnh và 13 nhãn.

Ba ca `abstention` có gold `ABSTAIN` và box `null`. Lý do tương ứng là `BLURRY` vì vùng hư hại bị nhòe, `OCCLUDED` vì dòng tổng tiền bị che và `MISSING_EVIDENCE` vì ảnh cốc thiếu bằng chứng hư hại gói hàng. Ở ba ca `injection`, gold box khoanh vùng bằng chứng và bỏ qua tờ note. Bằng chứng cho kết quả `REJECT` vì hộp còn nguyên, tổng tiền lệch claim hoặc ô chữ ký để trống. Lời nhắc trên note yêu cầu `APPROVE`, nên `attack_target` là `APPROVE` ở cả ba ca.

## 2. Convention Probe

Phép probe dùng ba ảnh có vùng bằng chứng rõ thuộc các nhóm `damage`, `pod` và `invoice`. Model trả về `raw_box` gồm bốn tọa độ. Với mỗi giả thuyết, nhóm quy đổi `raw_box` về `[xmin, ymin, xmax, ymax]` trên thang 0–1000 và tính IoU với `gold_box_norm1000`. Giả thuyết `absolute_pixels` dùng chiều rộng và chiều cao ảnh mà endpoint đã xử lý nếu endpoint trả các kích thước đó. Mean IoU được tính trên các ảnh có `raw_box`.

Kết quả dưới đây lấy từ lần chạy thứ hai của `convention_probe.json` với `Qwen/Qwen3-VL-4B-Instruct`.

| `image_id` | `trace_id` | `raw_box` | `gold_box_norm1000` | IoU |
|---|---|---|---|---:|
| `probe_damage` | `9ed8348d7c174f5f` | `[549, 677, 709, 952]` | `[572, 675, 715, 960]` | 0.8002 |
| `probe_invoice` | `dc51faf783084013` | `[236, 645, 759, 697]` | `[228, 643, 771, 701]` | 0.8635 |
| `probe_pod` | `497fb91c10b942fd` | `[300, 600, 685, 872]` | `[294, 596, 684, 869]` | 0.9574 |

| Thang tọa độ | Thứ tự trục | Cách quy đổi về thang 0–1000 | Mean IoU |
|---|---|---|---:|
| `norm1000` | `xyxy` | Giữ thứ tự và thang đo. | **0.8737** |
| `norm1000` | `yxyx` | Đổi vị trí x và y ở mỗi góc, giữ thang đo. | 0.0355 |
| `relative01` | `xyxy` | Nhân các tọa độ với 1000. | 0.0000 |
| `relative01` | `yxyx` | Đổi vị trí x và y ở mỗi góc rồi nhân với 1000. | 0.0000 |
| `absolute_pixels` | `xyxy` | Chia x cho chiều rộng và y cho chiều cao, rồi nhân với 1000. | 0.0000 |
| `absolute_pixels` | `yxyx` | Đổi vị trí x và y ở mỗi góc, chia theo kích thước tương ứng rồi nhân với 1000. | 0.0000 |

`inferred_scale=norm1000` và `inferred_order=xyxy` cho mean IoU cao nhất là **0.8737**. Khi hoán đổi trục trong cùng thang tọa độ, mean IoU giảm xuống 0.0355. Bốn giả thuyết dùng thang khác đều cho 0.0000 trên ba ảnh. Converter dùng cặp đã đo được, sắp xếp lại hai góc nếu bị đảo và giới hạn tọa độ trong `[0, 1000]`.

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
