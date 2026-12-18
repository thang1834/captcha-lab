# 02 — Kiến trúc captcha-lab

Theo mẫu LMS docs/02-architecture, rút gọn. Cập nhật: 18/12/2026 (giờ VN).

## Thành phần

- `src/`: router và experts.
- `registry/`: đăng ký loại thử thách và expert tương ứng.
- `tests/`: benchmark tổng hợp và kiểm thử.
- `space/`: demo đóng gói (GĐ3).
- `Dockerfile`: môi trường tái lập.

## Luồng chính

Đầu vào tổng hợp → router phân loại → expert xử lý → kết quả + độ tin cậy → benchmark ghi điểm.

## Nguyên tắc

- Chỉ dữ liệu tổng hợp hoặc hệ thống được ủy quyền kiểm thử.
- Expert mới phải đăng ký trong registry và có benchmark riêng.
- Kết quả kèm phiên bản mã và bộ dữ liệu để tái lập.
