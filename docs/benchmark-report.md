# Báo cáo benchmark synthetic

Chạy ngày 2026-12-16, seed 42, 30 case/expert (router: 40 case), CPU máy
cloud. Lệnh tái lập: `captcha-lab benchmark --cases 30 --seed 42`.

| Expert | Kết quả | Ghi chú |
|---|---|---|
| slider | 30/30 trong ≤2px, lỗi TB 0px | Mảnh ghép cắt nguyên từ ảnh nền synthetic |
| rotate | 30/30 trong ≤3°, lỗi TB 0,114° | Có ảnh tham chiếu, xoay bằng Pillow |
| click | 30/30 trong ≤2px, lỗi TB 0px | Template icon cắt nguyên từ ảnh nền |
| math | 30/30 exact | Biểu thức sinh ngẫu nhiên, parser AST |
| audio_normalize | 30/30 exact | Chỉ đo chuẩn hóa transcript, không đo ASR |
| router_classifier | 40/40 | Layout synthetic phân biệt theo thiết kế |
| grid_selection_logic | 30/30 exact | Chỉ đo logic chọn ô từ điểm số, không đo vision |

## Đọc số này thế nào cho đúng

Đây là benchmark **pipeline**, không phải benchmark captcha thật. Nó chứng
minh router/expert/CLI chạy đúng đầu-cuối và không hồi quy khi sửa code.
Độ chính xác trên dữ liệu thật phụ thuộc hoàn toàn vào dữ liệu bạn được phép
dùng để train/đánh giá: hãy thay generator synthetic bằng manifest của bạn
(`training.load_manifest`, `text_metrics`) và ghi kết quả vào
`registry/models.yaml` mục `local_benchmark`.

## Đo bổ sung expert text/số (2026-12-16, synthetic)

| Engine | Ảnh số sạch | Ảnh số méo/nhiễu/xoay/đổi font | Tốc độ |
|---|---|---|---|
| ddddocr (local CPU) | 20/20 | 30/30 | ~0,05 giây/ảnh |
| digits-space (CRNN-CTC của maintainer, Space captcha-v2) | 0/2 trên font ngoài miền train | chưa đo | ~13 giây/ảnh, có lượt timeout 60 giây |

Kết luận: ddddocr là expert text/số mặc định (CLI đã mặc định `--engine
ddddocr`); digits-space giữ trong registry để tham chiếu, không làm mặc
định. Số của digits-space đo trên font lạ ngoài miền train nên không kết
luận về độ chính xác trên đúng loại captcha nó được train.

Chưa đo được (thiếu dependency/GPU): TrOCR, ASR faster-whisper, CLIP grid,
train CRNN. Các adapter đó abstain sạch khi chưa cài và có test cho hành
vi abstain.
