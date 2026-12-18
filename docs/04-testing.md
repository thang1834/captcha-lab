# 04 — Kiểm thử captcha-lab

Theo mẫu LMS docs/04-testing, rút gọn. Cập nhật: 18/12/2026 (giờ VN).

## Phạm vi test

- Router: phân loại đúng loại thử thách tổng hợp, định tuyến đúng expert.
- Experts: benchmark theo loại, ghi độ chính xác và độ tin cậy.
- Registry: expert chưa đăng ký thì không được chạy.
- Tái lập: cùng mã + dữ liệu cho cùng kết quả (trong sai số ghi rõ).

## Cách chạy

Chạy bộ test/benchmark trong `tests/` trước mỗi commit; chỉ dùng dữ liệu tổng hợp hoặc hệ thống được ủy quyền.

## Tiêu chí đạt

Kết quả benchmark kèm phiên bản mã/dữ liệu, không tuyên bố vượt phạm vi đã đo.
