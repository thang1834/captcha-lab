---
title: captcha-lab
emoji: 🧩
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
license: mit
short_description: Router + experts + synthetic benchmark for captcha research
---

# captcha-lab — Hugging Face ZeroGPU Space

Bản demo/test free của [thang1834/captcha-lab](https://github.com/thang1834/captcha-lab):
router + expert chuyên biệt (slider, rotate, click, math, text TrOCR) và
benchmark synthetic. Phạm vi: nghiên cứu độ khó captcha, accessibility, và
kiểm thử hệ thống của chính bạn hoặc hệ thống được phép test.

## Cách tạo Space (free)

1. Đăng nhập Hugging Face, vào **New Space**, đặt tên `captcha-lab`.
2. SDK: **Gradio**. Hardware: **ZeroGPU** (tài khoản free đủ điều kiện được
   host tối đa 2 Space ZeroGPU; Gradio/Docker trên CPU hiện cần gói PRO).
3. Visibility: Public để test free, hoặc Private nếu tài khoản của bạn hỗ trợ.
4. Upload đúng 3 file ở thư mục `space/` của repo GitHub lên **root** của
   Space: `app.py`, `requirements.txt`, `README.md` (file này).
5. Chờ build xong rồi mở Space: các tab Slider/Rotate/Click/Math/Benchmark
   chạy CPU, không tốn quota GPU; tab Text (TrOCR) mới xin một lát ZeroGPU.

## Lưu ý quota và vận hành

- ZeroGPU là GPU dùng chung theo quota ngày của tài khoản/người xem; hết
  quota thì tab TrOCR phải chờ reset, các tab CPU vẫn chạy.
- Space free ngủ khi lâu không ai dùng; lần mở đầu tiên sẽ chậm do build/nạp
  model.
- Đây là bản demo/test, không phải API production: đừng gửi dữ liệu nhạy cảm
  hay captcha thật của bên thứ ba lên Space public.
- Model TrOCR do người dùng tự nhập model id và tự kiểm tra license; Space
  không đóng gói sẵn weights của ai.

## Chạy local để kiểm tra trước

```bash
pip install gradio spaces
pip install -e .
python space/app.py
```
