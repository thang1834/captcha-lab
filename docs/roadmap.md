# Roadmap

## MVP (0.1.0) — xong 2026-12-16

- Catalog các họ captcha (`docs/catalog.md`) và registry model/dataset có
  license + nguồn + ngày kiểm tra (`registry/models.yaml`).
- Router bảo thủ: phân loại theo đầu vào caller cung cấp, abstain khi thiếu
  tín hiệu hoặc thuộc họ invisible/proof-of-work.
- Expert `slider`: định vị mảnh ghép bằng normalised cross-correlation.
- Expert `rotate`: ước lượng góc giữa ảnh tham chiếu và ảnh đã xoay.
- Expert `text`: adapter ddddocr và TrOCR (optional dependency).
- Benchmark synthetic + CLI trả JSON thống nhất.

## Giai đoạn 2 (0.2.0) — xong 2026-12-16

- Expert `click`: định vị dãy template icon/ký tự theo thứ tự, trả tâm điểm.
- Expert `audio`: adapter faster-whisper + chuẩn hóa transcript tiếng
  Việt/Anh thành mã (phần chuẩn hóa có unit test).
- Expert `math`: trích biểu thức từ text/OCR và tính bằng AST an toàn.
- Router classifier học máy (nearest-centroid trên đặc trưng ảnh + edge
  profile), train/lưu/nạp JSON, abstain theo margin; benchmark synthetic
  kèm trong `captcha-lab benchmark`.
- Training pipeline: charset + CTC decode, manifest CSV, sinh dataset text
  synthetic, chuyển đổi nhãn YOLO, config fine-tune TrOCR, trainer CRNN-CTC
  (cần extra `train`, experimental, nên chạy GPU).

## Giai đoạn 3 (0.3.0) — xong 2026-12-16

- Expert `grid`: chia ô, logic chọn ô theo điểm số, adapter CLIP
  (extra `grid`, caller tự chọn/kiểm tra model id).
- API FastAPI (`captcha-lab[api]`, `uvicorn captcha_lab.api:app`) bọc cùng
  schema CLI: `/health`, `/route`, `/math`, `/slider`, `/rotate`, `/click`,
  `/benchmark`.
- `Dockerfile` CPU cho API.
- Báo cáo benchmark: `docs/benchmark-report.md`.
- CI GitHub Actions chạy pytest (Python 3.10 + 3.12) và benchmark smoke test.

## Cập nhật 2026-12-16/17

- Space ZeroGPU đã live (Thangnd163063/captcha-lab, 7 tab gồm tab
  số/text ddddocr chạy CPU), smoke test Math + ddddocr + Benchmark đạt.
- ddddocr đo trên synthetic digits 20/20 sạch, 30/30 méo, ~0,05 giây/ảnh
  và là expert text/số mặc định. Adapter model số riêng của maintainer
  đã gỡ khỏi lab theo quyết định 2026-12-17.

## Việc còn lại phụ thuộc dữ liệu/máy của bạn

- Đo OCR/ASR/CLIP/CRNN trên dữ liệu thật bạn có quyền dùng, ghi
  `local_benchmark` vào registry. Môi trường phát triển hiện tại không có
  torch/GPU nên các adapter đó mới kiểm chứng ở mức abstain + logic thuần.
- Train detector click/grid trên dataset tự gán nhãn nếu cần icon chưa biết
  template.
- Cập nhật registry định kỳ khi model đổi license/phiên bản.

## Ngoài phạm vi (non-goals)

- Stealth fingerprint, proxy rotation, token harvesting, giả lập hành vi để
  vượt hệ thống chống bot của bên thứ ba.
- Tự động giải captcha trên dịch vụ không được phép test.
- Commit weights/dataset của người khác vào repo.
