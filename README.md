# captcha-lab

Router + experts + benchmark cho nghiên cứu CAPTCHA: phân loại họ captcha,
chuyển cho expert chuyên biệt (text, slider, rotate, click, math, audio,
grid), và đo độ chính xác trên dữ liệu synthetic/tự tạo thay vì tin con số
công bố. Catalog ở `docs/catalog.md`, registry model/dataset ở
`registry/models.yaml`, báo cáo benchmark ở `docs/benchmark-report.md`.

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
pip install -e ".[audio]"        # + faster-whisper
pip install -e ".[grid]"         # + CLIP cho grid
pip install -e ".[train]"        # + torch cho trainer CRNN
pip install -e ".[api]"          # + FastAPI/uvicorn
pip install -e ".[dev]"          # + pytest
```

## Dùng nhanh (CLI)

```bash
captcha-lab slider background.png piece.png [--edges]
captcha-lab rotate reference.png rotated.png
captcha-lab click background.png icon1.png icon2.png icon3.png
captcha-lab text captcha.png --engine ddddocr
captcha-lab math "26 + 7 = ?"
captcha-lab math captcha.png --image --engine ddddocr
captcha-lab audio recording.wav --model-id small --language vi
captcha-lab audio --transcript "bốn hai chín"
captcha-lab grid grid.png "bus" --model-id <clip-model-id-da-kiem-tra-license>
captcha-lab route --piece
captcha-lab benchmark --cases 30 --seed 42
```

Mọi lệnh trả JSON cùng schema: `task`, `answer`, `confidence`, `abstained`,
`model`, `latency_ms`. `abstained=true` nghĩa là expert từ chối đoán
(confidence thấp/thiếu dependency) — hãy chuyển người thật hoặc expert khác.

## API + Docker

```bash
pip install -e ".[api]"
uvicorn captcha_lab.api:app --host 127.0.0.1 --port 8000
# hoặc: docker build -t captcha-lab . && docker run -p 8000:8000 captcha-lab
```

Endpoints: `GET /health`, `POST /route`, `POST /math`, `POST /slider`,
`POST /rotate`, `POST /click`, `GET /benchmark`. Chỉ bind trong mạng của
bạn; đây không phải dịch vụ giải captcha công cộng.

## Hugging Face ZeroGPU Space (test free)

Thư mục `space/` chứa bản Gradio Space chạy trên ZeroGPU của Hugging Face:
upload 3 file `app.py`, `requirements.txt`, `README.md` lên root của một
Gradio Space chọn hardware ZeroGPU. Các tab CPU không tốn quota GPU, chỉ tab
TrOCR xin lát GPU. Hướng dẫn và lưu ý quota ở `space/README.md`.

## Router classifier + training

```python
from captcha_lab import RouterClassifier
from captcha_lab.training import generate_synthetic_dataset, train_crnn

# Router học máy: train trên ảnh đã gán nhãn của bạn, so với router luật
# trên tập held-out trước khi dùng.
clf = RouterClassifier.train([(image, "text"), (image2, "grid"), ...])
clf.save("router.json")

# Dataset text synthetic + trainer CRNN-CTC (cần extra train, nên có GPU)
manifest = generate_synthetic_dataset("data/synthetic", 5000)
train_crnn(manifest, "checkpoints/crnn", epochs=20)
```

## Cấu trúc

```text
docs/catalog.md            # bản đồ họ captcha -> expert -> hướng model
docs/roadmap.md            # các giai đoạn + non-goals
docs/benchmark-report.md   # số đo synthetic + cách đọc đúng
registry/models.yaml       # model/dataset: nguồn, license, số công bố
src/captcha_lab/
  router.py                # router luật, abstain khi thiếu tín hiệu
  router_classifier.py     # router học máy nearest-centroid
  slider.py  rotate.py     # NCC / polar correlation
  click.py   grid.py       # click theo thứ tự / chọn ô ảnh
  text.py    math_expert.py  audio.py
  training.py              # dataset synthetic, CRNN, YOLO labels
  benchmark.py  cli.py  api.py
tests/                     # pytest trên case synthetic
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
authorised to test. Experts: slider localisation, rotation estimation,
click-in-order template location, text OCR adapters (ddddocr/TrOCR), math
parsing, audio transcription normalisation (faster-whisper adapter), grid
tile selection (CLIP adapter), a trainable router classifier, CRNN training
utilities, a FastAPI service and Docker image. It deliberately contains no
stealth, proxy, token harvesting, or behaviour-simulation tooling for
bypassing third-party anti-bot systems.

## License

MIT — xem `LICENSE`. Model/dataset bên thứ ba giữ license riêng của họ, ghi
trong `registry/models.yaml`.
