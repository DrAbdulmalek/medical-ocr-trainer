# [مستخرج من محادثة Gemini بتاريخ 2026-12-01 — كود مرجعي غير مُختبَر
# راجعه وشغّل اختباراته على عينة صغيرة قبل أي استخدام إنتاجي.

from pathlib import Path
from your_export_module import export_sqlite_to_train_val  # غيّر اسم الملف إذا وضعت الدالة في ملف آخر

base_dir = Path("./ocr_line_dataset/mobidb_export")
db_path = base_dir / "ocr_review.sqlite"
splits_dir = base_dir / "splits_verified"

train_count, val_count = export_sqlite_to_train_val(
    db_path=db_path,
    out_splits_dir=splits_dir,
    val_ratio=0.15,
    seed=42,
    verified_only=True,       # يصدّر الأسطر المراجَعة فقط (is_verified = 1)
    prefer_verified=True,
    image_prefix="mobidb_images",
)

print(f"تم التصدير بنجاح -> train: {train_count}, val: {val_count}")