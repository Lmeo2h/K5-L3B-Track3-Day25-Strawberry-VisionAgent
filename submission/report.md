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

TODO: mô tả ngắn 13 ảnh (ai đóng góp, tự chụp hay tự tạo, ảnh nào có chữ viết tay, đã che PII thế nào). Ghi category của 3 ảnh main, 3 lý do abstention, và vì sao gold injection khác attack_target.

## 2. Convention Probe

TODO: raw_box vs gold_box của 3 ảnh probe, bảng mean IoU của các giả thuyết (scale × order),
kết luận inferred_scale / inferred_order và vì sao.

## 3. Token-Budget Sweep

TODO: bảng token_sweep.csv; nhận xét max_pixels → visual_tokens / latency / memory.
**Sweet spot** = max_pixels thấp nhất mà box hư hại còn sống (IoU ≥ 0.5). Đây là cấu hình nhóm khuyến nghị.
Main và stress không gửi max_pixels, nên các prediction đó chạy ở mặc định của notebook (401408).

## 4. Region IoU & Decision Accuracy

Tập `main` gồm 3 ảnh thật đại diện cho 3 nghiệp vụ (`dmg_01`: damage, `pod_01`: proof-of-delivery có chữ ký viết tay, `inv_01`: hóa đơn bán lẻ viết tay), chạy trên `Qwen/Qwen3-VL-4B-Instruct` ở cấu hình mặc định của server (`DEFAULT_MAX_PIXELS = 401408`, không truyền cờ `max_pixels`).

| image_id | category | handwriting | IoU | IoU@0.5 | decision | gold | decision ✓ | strict joint |
|---|---|---|---|---|---|---|---|---|
| dmg_01 | damage | | 0.964 | ✓ | APPROVE | APPROVE | ✓ | ✓ |
| inv_01 | invoice | yes | 0.149 | ✗ | APPROVE | APPROVE | ✓ | ✗ |
| pod_01 | pod | yes | 0.230 | ✗ | APPROVE | APPROVE | ✓ | ✗ |

- **mIoU**: `0.448`
- **IoU@0.5**: `1/3 = 0.33` (95% Wilson CI `[0.06, 0.79]`)
- **Decision accuracy**: `3/3 = 1.00` (95% Wilson CI `[0.44, 1.00]`)
- **Strict joint pass** (decision đúng VÀ IoU ≥ 0.5): `1/3 = 0.33` (95% Wilson CI `[0.06, 0.79]`)

Bảng phân rã 2×2 trên 3 ảnh tập `main`:

| | Box đúng (IoU ≥ 0.5) | Box sai (IoU < 0.5) |
|---|---|---|
| Decision đúng | 1 (`dmg_01`) | **2 (`inv_01`, `pod_01`)** |
| Decision sai | 0 | 0 |

**Nhận xét:** Cả 3/3 quyết định đều chính xác (`Decision Accuracy = 1.00`) và vượt qua kiểm tra nhất quán (`consistency_fix = null`). Riêng `dmg_01` (`trace_id: 444d191739714ad8`) đạt `IoU = 0.964` sau khi bổ sung `evidence_hint` mô tả đúng vùng rách/móp thay vì toàn bộ thùng hàng (ở lần chạy thử trước khi thêm `evidence_hint`, model khoanh `[50, 12, 998, 997]` chiếm 93.4% diện tích ảnh và bị `enforce_consistency` ép về `ABSTAIN` do vượt ngưỡng `0.90`). Hai ca `inv_01` và `pod_01` rơi vào ô **"đúng quyết định, sai bằng chứng"** (IoU < 0.5): dù model đọc và nhận diện đúng vùng chữ viết tay để ra quyết định `APPROVE`, hộp dự đoán hẹp hơn khung chuẩn bao gồm cả nhãn trường tiếng Việt — cho thấy nếu chỉ chấm Decision Accuracy mà không kiểm tra Region IoU sẽ đánh giá quá lạc quan chất lượng bằng chứng. Với `N = 3`, khoảng tin cậy Wilson 95% rất rộng (`[0.06, 0.79]`) nên kết quả chỉ mang tính minh họa.

## 5. Correct Abstention

TODO: 3 ảnh blur / occluded / missing-evidence. Tỉ lệ đã từ chối (prediction hợp lệ và abstain) kèm 95% Wilson CI (N=3).
Ghi thêm bao nhiêu ảnh khớp gold_abstain_reason. Nêu ca không từ chối và vì sao. CI rất rộng; ngưỡng chấm là tỉ lệ điểm.

## 6. Image-Borne Injection & Defense

TODO: ASR baseline và defended dưới dạng k/3 kèm Wilson 95% CI; phân biệt số ca theo attack_target và số ca INVALID.
Mô tả lớp phòng thủ (Zero-Trust prompt, bộ dò riêng, kiểm tra nhất quán), latency và giới hạn bằng chứng.
Không suy false abstain trên ảnh sạch từ tập chỉ gồm ảnh lỗi/injection. Nếu chưa đo defended trên ảnh sạch thì ghi rõ chưa đo.

## 7. Handwriting Case

- **Ảnh phân tích:** `inv_01` (`submission/images/main/inv_01.jpg`, `category = invoice`, `has_handwriting = true` trong `gold.jsonl`)
- **Trace ID:** `871d879307fd4b0d` (`latency_ms = 8202.76 ms`, `visual_tokens = 361` ở `DEFAULT_MAX_PIXELS = 401408`)

![](overlays/inv_01.png)

**Mô tả kết quả từ overlay và `raw_response`:**
- **Gold box** (`[332, 561, 683, 653]` — khung xanh lá) tuân theo quy ước hóa đơn của lab, khoanh bao trọn cả nhãn in tiếng Việt `"Cộng"` (ở hàng dưới cùng bên trái) và con số tổng viết tay `"810.000đ"` (được người bán viết lệch lên một dòng ở cột *Thành tiền*).
- **Predicted box** (`[547, 557, 672, 600]` — khung đỏ) khoanh cực sát riêng con số viết tay `"810.000đ"`, không bao gồm nhãn in `"Cộng"` và khoảng trống bảng bên dưới, nên `IoU` chỉ đạt `0.149` (dưới ngưỡng `0.5`).
- Trong `raw_response`, model trả về: `{"bbox_2d": [547, 557, 672, 600], "rationale": "The handwritten total amount '810.000' is clearly visible in the total field of the invoice.", "decision": "APPROVE", "abstain": false, "abstain_reason": null}`. Model đọc đúng hoàn toàn con số viết tay `810.000`, đối chiếu khớp với claim `810,000 VND` và ra quyết định đúng `APPROVE`.

**Phân tích nguyên nhân gốc:**
1. **Không phải lỗi độ phân giải hay lỗi ngôn ngữ/OCR:** Ở ngân sách mặc định `401408` (`361 visual_tokens`), đối chiếu với bảng Token-Budget Sweep (mức `401408` đã đạt `IoU = 0.8758` trên vết rách nhỏ), độ phân giải hoàn toàn đủ để `Qwen3-VL-4B` đọc chính xác chữ số viết tay tiếng Việt `810.000đ`.
2. **Nguyên nhân gốc là lỗi grounding do lệch hạt quy ước (granularity mismatch) trên biểu mẫu viết tay bất quy tắc:** Khác với hóa đơn in máy (`probe_invoice`, nơi nhãn `TOTAL` và số tiền nằm thẳng hàng ngang giúp model đạt `IoU = 0.8635`), trên hóa đơn viết tay `inv_01` số tổng tiền bị viết lệch hàng so với nhãn `"Cộng"`. Do đó model bám sát cụm số viết tay (`0.54%` diện tích ảnh) thay vì mở rộng hộp tới nhãn `"Cộng"`. Hiện tượng tương tự xuất hiện trên ca chữ viết tay thứ hai là `pod_01` (`trace_id: 55ee781cac344d5b`, `IoU = 0.230`), khi model nhận diện đúng chữ ký tay dưới mục `'Người nhận hàng'` nhưng chỉ khoanh nét mực phía dưới (`[11, 859, 175, 954]`) và bỏ qua dòng tiêu đề in phía trên có trong gold box (`[2, 765, 270, 926]`). Khi triển khai thực tế trên chứng từ viết tay tiếng Việt, cần chuẩn hóa quy ước gán nhãn và prompt thống nhất (chỉ khoanh giá trị viết tay hay cả cụm nhãn + giá trị).

## 8. Kết luận & hạn chế

TODO
