# [مستخرج من محادثة Gemini بتاريخ 2026-12-01 — كود مرجعي غير مُختبَر
# راجعه وشغّل اختباراته على عينة صغيرة قبل أي استخدام إنتاجي.

import csv
from pathlib import Path
import random
import sqlite3


def export_sqlite_to_train_val(
    db_path: Path,
    out_splits_dir: Path,
    val_ratio: float = 0.15,
    seed: int = 42,
    verified_only: bool = False,
    prefer_verified: bool = True,
    image_prefix: str = "mobidb_images",
) -> tuple[int, int]:
    """
    تصدير الأسطر الصالحة للتدريب من قاعدة SQLite إلى train.csv و val.csv.

    :param db_path: مسار ملف ocr_review.sqlite.
    :param out_splits_dir: مجلد حفظ train.csv و val.csv.
    :param val_ratio: نسبة التحقق (مثلاً 0.15 تعني 15%).
    :param seed: بذرة العشوائية لضمان قابلية تكرار التقسيم.
    :param verified_only: إذا كانت True يُصدّر فقط السطور التي is_verified = 1.
    :param prefer_verified: إذا كانت True يرتّب السطور بحيث تبدأ بالمراجَعة (is_verified = 1)
           إذا أردت أخذ حد أقصى أو فحص التوزيع، مع الحفاظ على التقسيم العشوائي ضمن كل فئة.
    :param image_prefix: بادئة المسار النسبي للصورة (مثل 'mobidb_images' أو 'lines').
    :return: عدد صفوف التدريب وعدد صفوف التحقق (train_count, val_count).
    """
    db_path = Path(db_path)
    out_splits_dir = Path(out_splits_dir)
    out_splits_dir.mkdir(parents=True, exist_ok=True)

    query = """
        SELECT
            line_id,
            line_image,
            effective_text,
            is_verified,
            is_handwritten,
            difficulty,
            source_page
        FROM ocr_lines
        WHERE crop_status = 'ok'
          AND TRIM(effective_text) <> ''
    """
    params: list = []
    if verified_only:
        query += " AND is_verified = 1"

    query += " ORDER BY id ASC;"

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in conn.execute(query, params).fetchall()]
    finally:
        conn.close()

    rng = random.Random(seed)
    prefix = image_prefix.strip("/\\")

    formatted_rows: list[dict] = []
    for r in rows:
        raw_img = (r.get("line_image") or "").strip().lstrip("/\\")
        if not raw_img:
            continue

        # تجنب تكرار البادئة إذا كانت موجودة مسبقاً في line_image
        if prefix and not raw_img.startswith(f"{prefix}/") and not raw_img.startswith(f"{prefix}\\"):
            rel_img_path = f"{prefix}/{raw_img}"
        else:
            rel_img_path = raw_img.replace("\\", "/")

        text = " ".join((r.get("effective_text") or "").strip().split())
        if not text:
            continue

        formatted_rows.append(
            {
                "source_type": "handwritten" if r.get("is_handwritten") else "printed",
                "image_path": rel_img_path,
                "text": text,
                "line_id": r.get("line_id", ""),
                "is_verified": int(r.get("is_verified") or 0),
                "difficulty": r.get("difficulty", "medium"),
                "source_page": r.get("source_page", ""),
            }
        )

    if prefer_verified and not verified_only:
        verified_part = [x for x in formatted_rows if x["is_verified"] == 1]
        unverified_part = [x for x in formatted_rows if x["is_verified"] == 0]
        rng.shuffle(verified_part)
        rng.shuffle(unverified_part)
        shuffled = verified_part + unverified_part
    else:
        shuffled = list(formatted_rows)
        rng.shuffle(shuffled)

    total = len(shuffled)
    if total == 0:
        val_rows: list[dict] = []
        train_rows: list[dict] = []
    elif total == 1:
        train_rows = shuffled
        val_rows = []
    else:
        val_count = max(1, min(total - 1, int(round(total * val_ratio))))
        val_rows = shuffled[:val_count]
        train_rows = shuffled[val_count:]

    fieldnames = [
        "source_type",
        "image_path",
        "text",
        "line_id",
        "is_verified",
        "difficulty",
        "source_page",
    ]

    train_csv = out_splits_dir / "train.csv"
    val_csv = out_splits_dir / "val.csv"

    for target_csv, subset in ((train_csv, train_rows), (val_csv, val_rows)):
        with open(target_csv, mode="w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(subset)

    verified_total = sum(1 for x in formatted_rows if x["is_verified"] == 1)
    print(
        f"تم تصدير {len(train_rows)} سطراً إلى {train_csv} "
        f"و {len(val_rows)} سطراً إلى {val_csv} "
        f"(الإجمالي الصالح: {total} | المراجَع منها: {verified_total})."
    )
    return len(train_rows), len(val_rows)


if __name__ == "__main__":
    base = Path("./ocr_line_dataset/mobidb_export")
    # export_sqlite_to_train_val(
    #     db_path=base / "ocr_review.sqlite",
    #     out_splits_dir=base / "splits_from_db",
    #     val_ratio=0.15,
    #     seed=42,
    #     verified_only=False,
    #     prefer_verified=True,
    #     image_prefix="mobidb_images",
    # )