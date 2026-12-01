# [مستخرج من محادثة Gemini بتاريخ 2026-12-01 — كود مرجعي غير مُختبَر
# راجعه وشغّل اختباراته على عينة صغيرة قبل أي استخدام إنتاجي.

from pathlib import Path
from your_dataset_module import build_dataloaders  # عدّل اسم الملف حسب ترتيبك للكود
from your_train_module import train_trocr


def run_trocr_from_exported_splits(
    mobidb_export_dir: Path,
    splits_dir: Path,
    model_name: str = "microsoft/trocr-base-handwritten",
    batch_size: int = 8,
    epochs: int = 5,
    lr: float = 4e-5,
    save_dir: Path = Path("./best_trocr_ar"),
) -> None:
    """
    ربط train.csv و val.csv المصدّرة من SQLite مباشرة مع DataLoaders وحلقة train_trocr.
    يُفترض أن مسار image_path داخل CSV نسبي بالنسبة إلى mobidb_export_dir (مثل mobidb_images/L00001_...).
    """
    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"

    if not train_csv.exists():
        raise FileNotFoundError(f"ملف التدريب غير موجود: {train_csv}")
    if not val_csv.exists():
        raise FileNotFoundError(f"ملف التحقق غير موجود: {val_csv}")

    train_loader, val_loader, processor = build_dataloaders(
        splits_dir=splits_dir,
        base_dir=mobidb_export_dir,
        model_name=model_name,
        batch_size=batch_size,
        num_workers=2,
    )

    if len(train_loader.dataset) == 0:
        raise RuntimeError(
            "مجموعة التدريب فارغة (0 عينة صالحة). تحقق من صحة قيم image_path ووجود الصور في base_dir."
        )

    train_trocr(
        train_loader=train_loader,
        val_loader=val_loader,
        processor=processor,
        model_name=model_name,
        epochs=epochs,
        lr=lr,
        save_dir=save_dir,
    )


if __name__ == "__main__":
    export_root = Path("./ocr_line_dataset/mobidb_export")
    splits_folder = export_root / "splits_verified"  # أو splits_from_db

    run_trocr_from_exported_splits(
        mobidb_export_dir=export_root,
        splits_dir=splits_folder,
        model_name="microsoft/trocr-base-handwritten",
        batch_size=8,
        epochs=5,
        lr=4e-5,
        save_dir=Path("./checkpoints/best_trocr_ar"),
    )