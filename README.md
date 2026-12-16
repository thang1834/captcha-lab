# captcha-lab

Router + experts + benchmark cho nghiên cứu CAPTCHA: phân loại họ captcha,
chuyển cho expert chuyên biệt (text OCR, slider, rotate, …), và đo độ chính
xác trên dữ liệu synthetic/tự tạo thay vì tin con số công bố.

> **Phạm vi:** nghiên cứu độ khó của captcha, khả năng tiếp cận
> (accessibility), và kiểm thử hệ thống của chính bạn hoặc hệ thống bạn được
> phép test. Repo này **không** chứa stealth fingerprint, proxy rotation,
> token harvesting hay giả lập hành vi để vượt hệ thống chống bot của bên
> thứ ba (Shopee, reCAPTCHA, hCaptcha, Turnstile, GeeTest, …). Với hệ thống
> của mình, hãy dùng test key/allowlist chính thức của nhà cung cấp.

## Cài đặt

```bash
pip install -e .                 # core: numpy + Pillow
pip install -e ".[ddddocr]"      # + text OCR offline (ddddocr/ONNX)
pip install -e ".[trocr]"        # + TrOCR qua Hugging Face
pip install -e ".[dev]"          # + pytest
```

## Dùng nhanh

```bash
# Định vị mảnh ghép slider trong ảnh nền
captcha-lab slider background.png piece.png
captcha-lab slider background.png piece.png --edges

# Ước lượng góc xoay so với ảnh tham chiếu
captcha-lab rotate reference.png rotated.png

# Đọc captcha text (cần extra ddddocr hoặc trocr)
captcha-lab text captcha.png --engine ddddocr
captcha-lab text captcha.png --engine trocr --model-id <hf-model-id-da-kiem-tra-license>

# Hỏi router expert nào phù hợp
captcha-lab route --piece
captcha-lab route --prompt "Select all images with buses"

# Benchmark synthetic (slider + rotate), không cần dữ liệu ngoài
captcha-lab benchmark --cases 30 --seed 42
```

Mọi lệnh trả JSON cùng schema: `task`, `answer`, `confidence`, `abstained`,
`model`, `latency_ms`. `abstained=true` nghĩa là expert từ chối đoán
(confidence thấp/thiếu dependency) — hãy chuyển người thật hoặc expert khác.

Dùng như thư viện:

```python
from captcha_lab import locate_piece, estimate_rotation, route

print(route(has_piece_image=True))          # -> slider
print(locate_piece("bg.png", "piece.png"))  # -> SolveResult(answer={"x":..,"y":..})
print(estimate_rotation("ref.png", "rot.png"))
```

## Cấu trúc

```text
docs/catalog.md        # bản đồ các họ captcha -> expert -> hướng model
docs/roadmap.md        # MVP, giai đoạn 2/3, non-goals
registry/models.yaml   # registry model/dataset: nguồn, license, độ chính xác công bố
src/captcha_lab/
  router.py            # phân loại task, abstain khi thiếu tín hiệu
  slider.py            # NCC template matching (NumPy FFT)
  rotate.py            # polar correlation ước lượng góc
  text.py              # adapter ddddocr / TrOCR (optional)
  benchmark.py         # sinh case synthetic + metrics
  cli.py               # CLI JSON
tests/                 # pytest trên case synthetic
```

## Nguyên tắc

1. Không một model nào giải mọi captcha — router + expert chuyên biệt.
2. Abstain thay vì đoán bừa.
3. Tự benchmark trên dữ liệu mình có quyền dùng; số synthetic của người khác
   không phải số của mình.
4. Kiểm tra license code/weights/dataset riêng rẽ trước khi dùng; không commit
   weights hay dataset vào repo.

## English summary

captcha-lab is a router + specialised experts + synthetic benchmark for
CAPTCHA research, accessibility work, and testing systems you own or are
authorised to test. MVP experts: slider piece localisation (NumPy NCC),
rotation estimation vs. a reference image (polar correlation), and text OCR
adapters for ddddocr/TrOCR. It deliberately contains no stealth, proxy, token
harvesting, or behaviour-simulation tooling for bypassing third-party
anti-bot systems.

## License

MIT — xem `LICENSE`. Model/dataset bên thứ ba giữ license riêng của họ, ghi
trong `registry/models.yaml`.
