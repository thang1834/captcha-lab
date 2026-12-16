# Roadmap

## MVP (0.1.0, hiện tại)

- Catalog các họ captcha (`docs/catalog.md`) và registry model/dataset có
  license + nguồn + ngày kiểm tra (`registry/models.yaml`).
- Router bảo thủ: phân loại theo đầu vào caller cung cấp, abstain khi thiếu
  tín hiệu hoặc thuộc họ invisible/proof-of-work.
- Expert `slider`: định vị mảnh ghép bằng normalised cross-correlation
  (NumPy/Pillow, CPU).
- Expert `rotate`: ước lượng góc giữa ảnh tham chiếu và ảnh đã xoay bằng
  tương quan cực.
- Expert `text`: adapter ddddocr và TrOCR (optional dependency, abstain khi
  chưa cài).
- Benchmark synthetic cho slider/rotate + metrics exact-match/CER cho text.
- CLI trả JSON thống nhất: `task`, `answer`, `confidence`, `abstained`,
  `model`, `latency_ms`.

## Giai đoạn 2

- Expert `click`: detector + OCR/classifier + matching, benchmark tọa độ.
- Expert `audio`: faster-whisper + chuẩn hóa chữ số/chữ cái tiếng Việt/Anh.
- Expert `math`: OCR biểu thức + parser an toàn (không `eval`).
- Router học máy (classifier ảnh) — chỉ bật khi benchmark thắng router luật.
- Training pipeline: CRNN-CTC cho text, fine-tune TrOCR, detector cho click.

## Giai đoạn 3

- Expert `grid`: CLIP/OWLv2/YOLO/VLM với ngưỡng abstain chặt.
- API service (FastAPI) bọc cùng schema CLI, Docker CPU.
- Báo cáo benchmark định kỳ, cập nhật registry khi model đổi license/phiên bản.

## Ngoài phạm vi (non-goals)

- Stealth fingerprint, proxy rotation, token harvesting, giả lập hành vi để
  vượt hệ thống chống bot của bên thứ ba.
- Tự động giải captcha trên dịch vụ không được phép test.
- Commit weights/dataset của người khác vào repo.
