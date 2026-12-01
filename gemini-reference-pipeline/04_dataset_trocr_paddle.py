# [مستخرج من محادثة Gemini بتاريخ 2026-12-01 — كود مرجعي غير مُختبَر
# راجعه وشغّل اختباراته على عينة صغيرة قبل أي استخدام إنتاجي.

import csv
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


class OCRLineDataset(Dataset):
    """Dataset لقراءة أسطر OCR من train.csv أو val.csv وتجهيزها لـ TrOCR."""

    def __init__(
        self,
        csv_path: Path,
        base_dir: Path,
        processor=None,
        max_target_length: int = 128,
        normalize_alef_ya: bool = False,
    ):
        self.csv_path = Path(csv_path)
        self.base_dir = Path(base_dir)
        self.processor = processor
        self.max_target_length = max_target_length
        self.normalize_alef_ya = normalize_alef_ya
        self.samples: list[tuple[Path, str]] = []

        self._load_samples()

    def _normalize_text(self, text: str) -> str:
        t = " ".join(text.strip().split())
        if self.normalize_alef_ya:
            # خيار اختياري لتوحيد الألف والياء عند الحاجة؛ أبقِه False للحفاظ على النص الأصلي
            t = t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي")
        return t

    def _load_samples(self) -> None:
        with open(self.csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rel_path = (row.get("image_path") or "").strip()
                raw_text = (row.get("text") or "").strip()
                if not rel_path or not raw_text:
                    continue
                img_full_path = self.base_dir / rel_path
                if img_full_path.exists():
                    self.samples.append((img_full_path, self._normalize_text(raw_text)))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, text = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.processor is None:
            # إرجاع خام مفيد للفحص أو المعالجات المخصصة
            return {
                "image": image,
                "text": text,
                "image_path": str(img_path),
            }

        # تجهيز المدخل البصري لـ TrOCR
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)

        # تجهيز النص المستهدف (Labels)
        labels = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
        ).input_ids

        # استبدال pad_token_id بـ -100 حتى لا يُحتسب في CrossEntropyLoss
        pad_id = self.processor.tokenizer.pad_token_id
        labels_tensor = torch.tensor(
            [token_id if token_id != pad_id else -100 for token_id in labels],
            dtype=torch.long,
        )

        return {
            "pixel_values": pixel_values,
            "labels": labels_tensor,
            "text": text,
        }


def export_paddleocr_labels(csv_path: Path, base_dir: Path, out_txt_path: Path) -> int:
    """تصدير ملف rec_gt.txt بصيغة PaddleOCR (مسار_الصورة<TAB>النص)."""
    count = 0
    out_txt_path.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f_in, open(
        out_txt_path, mode="w", encoding="utf-8", newline="\n"
    ) as f_out:
        reader = csv.DictReader(f_in)
        for row in reader:
            rel_path = (row.get("image_path") or "").strip()
            text = " ".join((row.get("text") or "").strip().split())
            if not rel_path or not text:
                continue
            full_path = (base_dir / rel_path).resolve()
            if full_path.exists():
                f_out.write(f"{full_path}\t{text}\n")
                count += 1

    return count


def build_dataloaders(
    splits_dir: Path,
    base_dir: Path,
    model_name: str = "microsoft/trocr-base-handwritten",
    batch_size: int = 8,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader, object]:
    """بناء DataLoader للتدريب والتحقق مع TrOCRProcessor."""
    from transformers import TrOCRProcessor

    processor = TrOCRProcessor.from_pretrained(model_name)

    train_dataset = OCRLineDataset(
        csv_path=splits_dir / "train.csv",
        base_dir=base_dir,
        processor=processor,
        max_target_length=128,
        normalize_alef_ya=False,
    )
    val_dataset = OCRLineDataset(
        csv_path=splits_dir / "val.csv",
        base_dir=base_dir,
        processor=processor,
        max_target_length=128,
        normalize_alef_ya=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    print(f"عدد عينات التدريب الجاهزة: {len(train_dataset)}")
    print(f"عدد عينات التحقق الجاهزة: {len(val_dataset)}")
    return train_loader, val_loader, processor


if __name__ == "__main__":
    dataset_root = Path("./ocr_line_dataset")
    splits_folder = dataset_root / "splits"

    # 1. تصدير ملفات التسمية لـ PaddleOCR (train_rec_gt.txt و val_rec_gt.txt)
    n_train_paddle = export_paddleocr_labels(
        splits_folder / "train.csv",
        dataset_root,
        splits_folder / "paddleocr_train_gt.txt",
    )
    n_val_paddle = export_paddleocr_labels(
        splits_folder / "val.csv",
        dataset_root,
        splits_folder / "paddleocr_val_gt.txt",
    )
    print(f"تم تصدير PaddleOCR: train={n_train_paddle} | val={n_val_paddle}")

    # 2. اختبار تحميل Dataset بدون نموذج (فحص سريع للمسارات والنصوص)
    raw_train_ds = OCRLineDataset(
        csv_path=splits_folder / "train.csv",
        base_dir=dataset_root,
        processor=None,
    )
    print(f"عينات مقروءة في OCRLineDataset: {len(raw_train_ds)}")
    if len(raw_train_ds) > 0:
        sample = raw_train_ds[0]
        print("مثال عينة:", sample["image_path"], "|", sample["text"])

    # 3. لتفعيل TrOCR DataLoaders (يتطلب اتصالاً لتحميل المعالج أو وجوده محلياً):
    # train_loader, val_loader, processor = build_dataloaders(
    #     splits_dir=splits_folder,
    #     base_dir=dataset_root,
    #     model_name="microsoft/trocr-base-handwritten",
    #     batch_size=8,
    #     num_workers=2,
    # )