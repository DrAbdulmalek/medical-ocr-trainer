# [مستخرج من محادثة Gemini بتاريخ 2026-12-01 — كود مرجعي غير مُختبَر
# راجعه وشغّل اختباراته على عينة صغيرة قبل أي استخدام إنتاجي.

import csv
from pathlib import Path
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

try:
    import arabic_reshaper
    from bidi.algorithm import get_display

    HAS_ARABIC_BIDI = True
except ImportError:
    HAS_ARABIC_BIDI = False


def shape_arabic(text: str) -> str:
    """ربط حروف النص العربي وضبط اتجاه العرض للرسم الدقيق على Pillow."""
    if not HAS_ARABIC_BIDI:
        return text
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)


def load_fonts(fonts_dir: Path, sizes: list[int]) -> list[tuple[ImageFont.FreeTypeFont, int]]:
    """تحميل الخطوط المتاحة من مجلد الخطوط بأحجام مختلفة."""
    font_exts = {".ttf", ".otf"}
    font_files = [
        p for p in fonts_dir.iterdir() if p.is_file() and p.suffix.lower() in font_exts
    ]
    loaded = []
    for fpath in font_files:
        for sz in sizes:
            try:
                loaded.append((ImageFont.truetype(str(fpath), sz), sz))
            except OSError:
                continue
    if not loaded:
        fallback = ImageFont.load_default()
        loaded = [(fallback, 24)]
    return loaded


def add_scanner_artifacts(img: Image.Image, rng: random.Random) -> Image.Image:
    """إضافة تشوهات تحاكي المسح الضوئي (ميلان، ضجيج ورق، تفاوت إضاءة، ضبابية خفيفة)."""
    # 1. ميلان طفيف جداً بالدرجات
    tilt = rng.uniform(-1.8, 1.8)
    bg_color = (242, 239, 232)
    img = img.rotate(tilt, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg_color)

    # 2. ضبابية خفيفة عشوائية أحياناً
    if rng.random() < 0.45:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.9)))

    arr = np.array(img, dtype=np.float32)
    h, w, _ = arr.shape

    # 3. تفاوت إضاءة تدريجي أفقي/عمودي كظل سكانر خفيف
    grad_x = np.linspace(rng.uniform(0.93, 1.04), rng.uniform(0.93, 1.04), w, dtype=np.float32)
    grad_y = np.linspace(rng.uniform(0.95, 1.03), rng.uniform(0.95, 1.03), h, dtype=np.float32)
    arr *= grad_x[None, :, None] * grad_y[:, None, None]

    # 4. ضجيج حبيبي (Gaussian noise)
    np_rng = np.random.default_rng(rng.randint(0, 10**9))
    noise = np_rng.normal(0.0, rng.uniform(3.0, 9.0), size=arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)

    return Image.fromarray(arr, mode="RGB")


def generate_synthetic_lines(
    texts: list[str],
    fonts_dir: Path,
    out_dir: Path,
    num_samples: int = 500,
    seed: int = 42,
) -> list[dict]:
    """توليد صور أسطر اصطناعية وحفظها مع قائمة السجلات."""
    rng = random.Random(seed)
    synth_img_dir = out_dir / "synthetic_lines"
    synth_img_dir.mkdir(parents=True, exist_ok=True)

    valid_texts = [t.strip() for t in texts if t and t.strip()]
    if not valid_texts:
        valid_texts = [
            "كسر في عظم الفخذ مع إزاحة بسيطة",
            "تقييم مدى حركة المفصل بعد الجراحة",
            "الترجمة الطبية العربية وتحديث المراجع",
        ]

    fonts = load_fonts(fonts_dir, sizes=[28, 32, 36, 40])
    records = []

    for i in range(1, num_samples + 1):
        raw_text = rng.choice(valid_texts)
        font, sz = rng.choice(fonts)
        display_text = shape_arabic(raw_text)

        # حساب أبعاد النص بدقة
        dummy_draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
        bbox = dummy_draw.textbbox((0, 0), display_text, font=font)
        text_w = max(1, bbox[2] - bbox[0])
        text_h = max(1, bbox[3] - bbox[1])

        pad_x = int(sz * 0.7)
        pad_y = int(sz * 0.55)
        canvas_w = text_w + pad_x * 2
        canvas_h = text_h + pad_y * 2

        paper_tone = rng.randint(235, 250)
        canvas = Image.new(
            "RGB", (canvas_w, canvas_h), (paper_tone, paper_tone - 2, paper_tone - 6)
        )
        draw = ImageDraw.Draw(canvas)

        ink_tone = rng.randint(15, 55)
        x_pos = pad_x - bbox[0]
        y_pos = pad_y - bbox[1]
        draw.text((x_pos, y_pos), display_text, font=font, fill=(ink_tone, ink_tone, ink_tone + 5))

        final_img = add_scanner_artifacts(canvas, rng)
        fname = f"synth_{i:05d}.png"
        fpath = synth_img_dir / fname
        final_img.save(fpath)

        records.append(
            {
                "source_type": "synthetic",
                "image_path": str(Path("synthetic_lines") / fname),
                "text": raw_text,
            }
        )

    return records


def load_texts_from_file(texts_file: Path) -> list[str]:
    """قراءة سطور نصية من ملف TXT أو عمود text من ملف CSV."""
    if not texts_file.exists():
        return []
    if texts_file.suffix.lower() == ".csv":
        out = []
        with open(texts_file, mode="r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                txt = (row.get("text") or "").strip()
                if txt:
                    out.append(txt)
        return out

    with open(texts_file, mode="r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def write_split_csv(csv_path: Path, rows: list[dict]) -> None:
    fieldnames = ["source_type", "image_path", "text"]
    with open(csv_path, mode="w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def split_dataset(
    real_csv: Path,
    out_dir: Path,
    synthetic_rows: list[dict],
    val_ratio: float = 0.15,
    include_synthetic_in_train: bool = True,
    seed: int = 42,
) -> None:
    """تقسيم البيانات الحقيقية المفرّغة إلى train و val، ودمج الاصطناعية في train إذا رغبت."""
    rng = random.Random(seed)
    real_transcribed = []

    with open(real_csv, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            txt = (row.get("text") or "").strip()
            rel_img = (row.get("output_file") or row.get("image_path") or "").strip()
            if row.get("status") == "accepted" and txt and rel_img:
                real_transcribed.append(
                    {
                        "source_type": "real",
                        "image_path": rel_img,
                        "text": txt,
                    }
                )

    rng.shuffle(real_transcribed)
    val_count = max(1, int(len(real_transcribed) * val_ratio)) if real_transcribed else 0
    val_rows = real_transcribed[:val_count]
    train_real_rows = real_transcribed[val_count:]

    train_rows = list(train_real_rows)
    if include_synthetic_in_train:
        train_rows.extend(synthetic_rows)
    rng.shuffle(train_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_split_csv(out_dir / "train.csv", train_rows)
    write_split_csv(out_dir / "val.csv", val_rows)

    print(f"مجموعة التحقق (val.csv): {len(val_rows)} سطر (حقيقي فقط)")
    print(
        f"مجموعة التدريب (train.csv): {len(train_rows)} سطر "
        f"(حقيقي: {len(train_real_rows)} | اصطناعي: {len(synthetic_rows) if include_synthetic_in_train else 0})"
    )


if __name__ == "__main__":
    dataset_dir = Path("./ocr_line_dataset")
    fonts_folder = Path("./arabic_fonts")  # ضع هنا ملفات .ttf أو .otf عربية
    sample_texts_file = Path("./sample_texts.txt")  # ملف نصي: سطر واحد لكل عبارة/ترجمة

    fonts_folder.mkdir(parents=True, exist_ok=True)
    texts = load_texts_from_file(sample_texts_file)

    synthetic_data = generate_synthetic_lines(
        texts=texts,
        fonts_dir=fonts_folder,
        out_dir=dataset_dir,
        num_samples=300,
        seed=42,
    )

    split_dataset(
        real_csv=dataset_dir / "dataset_lines.csv",
        out_dir=dataset_dir / "splits",
        synthetic_rows=synthetic_data,
        val_ratio=0.15,
        include_synthetic_in_train=True,
        seed=42,
    )