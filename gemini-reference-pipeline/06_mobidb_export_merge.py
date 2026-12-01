# [مستخرج من محادثة Gemini بتاريخ 2026-12-01 — كود مرجعي غير مُختبَر
# راجعه وشغّل اختباراته على عينة صغيرة قبل أي استخدام إنتاجي.

import csv
from pathlib import Path
import shutil


def build_mobidb_table(
    dataset_csv: Path,
    dataset_root: Path,
    out_dir: Path,
    copy_images_to_flat_folder: bool = True,
    include_rejected: bool = False,
) -> Path:
    """
    توليد ملف CSV مناسب للاستيراد في MobiDB لمراجعة وتصحيح قصاصات OCR.

    :param copy_images_to_flat_folder: إذا كانت True ينسخ صور الأسطر المقبولة إلى مجلد mobidb_images
           لتسهيل نقلها وربطها ضمن MobiDB دون مسارات فرعية معقدة.
    :param include_rejected: إذا كانت True يضم الصفوف المستبعدة مسبقاً لتصنيفها يدوياً.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    flat_imgs_dir = out_dir / "mobidb_images"
    if copy_images_to_flat_folder:
        flat_imgs_dir.mkdir(parents=True, exist_ok=True)

    mobidb_rows: list[dict] = []
    counter = 0

    with open(dataset_csv, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            status = (row.get("status") or "").strip().lower()
            if status != "accepted" and not include_rejected:
                continue

            rel_img = (row.get("output_file") or row.get("image_path") or "").strip()
            if not rel_img:
                continue

            src_img_path = dataset_root / rel_img
            if not src_img_path.exists():
                continue

            counter += 1
            line_id = f"L{counter:05d}"

            if copy_images_to_flat_folder:
                target_name = f"{line_id}_{src_img_path.name}"
                shutil.copy2(src_img_path, flat_imgs_dir / target_name)
                image_col_value = target_name
            else:
                image_col_value = rel_img

            ocr_text = " ".join((row.get("text") or "").strip().split())
            initial_crop_status = "ok" if status == "accepted" else "bad_crop"

            mobidb_rows.append(
                {
                    "line_image": image_col_value,
                    "ocr_text": ocr_text,
                    "corrected_text": "",
                    "is_verified": "FALSE",
                    "crop_status": initial_crop_status,
                    "is_handwritten": "TRUE",
                    "difficulty": "medium",
                    "reviewer_notes": "",
                    "line_id": line_id,
                    "source_page": (row.get("source_page") or "").strip(),
                }
            )

    out_csv = out_dir / "mobidb_ocr_review.csv"
    fieldnames = [
        "line_image",
        "ocr_text",
        "corrected_text",
        "is_verified",
        "crop_status",
        "is_handwritten",
        "difficulty",
        "reviewer_notes",
        "line_id",
        "source_page",
    ]

    with open(out_csv, mode="w", encoding="utf-8-sig", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(mobidb_rows)

    print(f"تم توليد {len(mobidb_rows)} صف في الملف: {out_csv}")
    if copy_images_to_flat_folder:
        print(f"تم نسخ الصور إلى: {flat_imgs_dir}")
    return out_csv


def merge_mobidb_back_to_training_csv(
    mobidb_csv: Path,
    out_training_csv: Path,
) -> int:
    """
    قراءة ملف CSV بعد التعديل في MobiDB وإنتاج جدول نظيف للتدريب:
    - يعتمد corrected_text إذا لم يكن فارغاً، وإلا يعتمد ocr_text.
    - يستبعد الصفوف التي تم تعليم crop_status فيها كـ bad_crop أو need_resegment.
    """
    clean_rows: list[dict] = []

    with open(mobidb_csv, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            crop_st = (row.get("crop_status") or "ok").strip().lower()
            if crop_st != "ok":
                continue

            corrected = " ".join((row.get("corrected_text") or "").strip().split())
            original = " ".join((row.get("ocr_text") or "").strip().split())
            final_text = corrected if corrected else original

            if not final_text:
                continue

            verified_val = (row.get("is_verified") or "FALSE").strip().upper()
            is_verified = verified_val in {"TRUE", "1", "YES", "✓", "✔"}

            clean_rows.append(
                {
                    "line_id": (row.get("line_id") or "").strip(),
                    "image_path": f"mobidb_images/{(row.get('line_image') or '').strip()}",
                    "text": final_text,
                    "is_verified": is_verified,
                    "difficulty": (row.get("difficulty") or "medium").strip(),
                    "notes": (row.get("reviewer_notes") or "").strip(),
                }
            )

    out_training_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "line_id",
        "image_path",
        "text",
        "is_verified",
        "difficulty",
        "notes",
    ]
    with open(out_training_csv, mode="w", encoding="utf-8-sig", newline="") as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(clean_rows)

    print(f"تم تجهيز {len(clean_rows)} سطراً صالحاً للتدريب في: {out_training_csv}")
    return len(clean_rows)


if __name__ == "__main__":
    dataset_dir = Path("./ocr_line_dataset")
    mobidb_out_dir = dataset_dir / "mobidb_export"

    mobidb_file = build_mobidb_table(
        dataset_csv=dataset_dir / "dataset_lines.csv",
        dataset_root=dataset_dir,
        out_dir=mobidb_out_dir,
        copy_images_to_flat_folder=True,
        include_rejected=False,
    )

    # عند إرجاع الملف من MobiDB بعد المراجعة، فعّل السطر التالي لإنتاج ملف التدريب المنقّح:
    # merge_mobidb_back_to_training_csv(
    #     mobidb_csv=mobidb_file,
    #     out_training_csv=mobidb_out_dir / "reviewed_for_training.csv",
    # )