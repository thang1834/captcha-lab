# Catalog các loại CAPTCHA

Cập nhật: 2026-12-16. Đây là bản đồ để chọn expert, không phải cam kết độ
chính xác trên bất kỳ nhà cung cấp nào. Mọi con số phải tự benchmark lại trên
dữ liệu bạn có quyền sử dụng.

| Họ captcha | Người dùng làm gì | Expert trong repo | Hướng model/công cụ tham khảo | Trạng thái |
|---|---|---|---|---|
| Text méo (chữ/số/chữ Hán) | Gõ chuỗi trong ảnh | `text` | ddddocr (ONNX), CRNN-CTC tự train, TrOCR fine-tune, PaddleOCR/EasyOCR baseline | MVP: adapter ddddocr + TrOCR |
| Toán/logic | Trả lời phép tính/câu hỏi | `math` | OCR đọc biểu thức + parser; VLM/LLM cho suy luận | Đã có: parser AST + OCR adapter |
| Slider / kéo mảnh ghép | Kéo mảnh vào khe | `slider` | Template matching (NCC), edge matching, detector tìm khe (YOLO/segmentation) | MVP: NCC NumPy |
| Xoay ảnh | Xoay về đúng chiều | `rotate` | Tương quan cực (polar correlation) khi có ảnh tham chiếu; RotNet/CNN khi không có | MVP: polar correlation |
| Click icon/ký tự theo thứ tự | Nhấn các điểm theo yêu cầu | `click` | Detector + OCR/classifier + matching (siamese/CLIP) + sắp xếp tọa độ | Đã có: template sequence; detector tự train cho icon lạ |
| Chọn ô ảnh 3×3 / 4×4 | Chọn mọi ô chứa vật thể | `grid` | YOLO, CLIP, OWLv2, VLM | Đã có: chia ô + chọn ô + adapter CLIP |
| Audio | Nghe và gõ lại | `audio` | ASR Whisper/faster-whisper + chuẩn hóa | Đã có: adapter faster-whisper + chuẩn hóa |
| Checkbox / invisible / managed | Không làm gì, hoặc tick một ô | — | Không có ảnh để giải: hệ thống chấm điểm phiên/trình duyệt/hành vi | Ngoài phạm vi bypass; dùng test key/allowlist chính thức cho hệ thống của mình |
| Proof-of-work / honeypot | Không làm gì | — | Bài toán tính toán / bẫy form | Ngoài phạm vi |

## Nguyên tắc chọn expert

1. **Router trước, expert sau.** Không có một model giải mọi loại; router phân
   loại rồi chuyển cho expert chuyên biệt (mẫu này cũng xuất hiện trên
   Hugging Face: router digits/math chuyển cho hai TrOCR expert).
2. **Abstain thay vì đoán.** Confidence thấp hoặc thiếu dependency thì trả
   `abstained=True` để chuyển người thật/expert khác.
3. **Benchmark trên dữ liệu của mình.** Model công bố độ chính xác trên dữ
   liệu synthetic của họ không chứng minh được gì trên dữ liệu của bạn.
4. **License trước khi dùng.** Kiểm tra license của code, weights và dataset
   riêng rẽ; ghi vào `registry/models.yaml`. Không commit weights/dataset vào
   repo này.
