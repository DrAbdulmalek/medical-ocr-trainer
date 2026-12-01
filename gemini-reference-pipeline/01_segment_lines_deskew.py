# [مستخرج من محادثة Gemini بتاريخ 2026-12-01 — كود مرجعي غير مُختبَر
# راجعه وشغّل اختباراته على عينة صغيرة قبل أي استخدام إنتاجي.

import csv
from pathlib import Path
import cv2
import numpy as np


def compute_sharpness(gray_img: np.ndarray) -> float:
    """حساب حدة الصورة باستخدام تباين Laplacian (قيم منخفضة تعني ضبابية شديدة)."""
    if gray_img.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray_img, cv2.CV_64F).var())


def ink_ratio(binary_inv: np.ndarray) -> float:
    """نسبة البكسلات السوداء (الحبر) إلى مساحة الصندوق."""
    if binary_inv.size == 0:
        return 0.0
    ink_pixels = cv2.countNonZero(binary_inv)
    return ink_pixels / float(binary_inv.size)


def estimate_skew_angle(gray: np.ndarray, max_angle: float = 15.0) -> float:
    """تقدير زاوية ميل الصفحة بالدرجات (موجبة = دوران عكس عقارب الساعة لتصحيح ميل للأعلى/الأسفل حسب الاتجاه)."""
    # تصغير مؤقت لتسريع الحساب وتقليل الضجيج الدقيق
    target_w = 1200
    h, w = gray.shape
    scale = target_w / float(w) if w > target_w else 1.0
    small_gray = (
        cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else gray
    )

    blurred = cv2.GaussianBlur(small_gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=25,
        C=12,
    )

    # وصل الحروف أفقياً قليلاً لتكوين مقاطع خطية تميل مع اتجاه السطور
    sh, sw = thresh.shape
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, sw // 45), 1))
    connected = cv2.dilate(thresh, horiz_kernel, iterations=1)

    edges = cv2.Canny(connected, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=80,
        minLineLength=max(40, sw // 12),
        maxLineGap=15,
    )

    angles = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = x2 - x1
            dy = y2 - y1
            if dx == 0:
                continue
            angle_deg = float(np.degrees(np.arctan2(dy, dx)))
            # نحتفظ بالخطوط القريبة من الأفقي ضمن المدى المسموح
            if abs(angle_deg) <= max_angle:
                angles.append(angle_deg)

    if angles:
        # الوسيط (Median) أكثر مقاومة للخطوط الشاذة (كالجداول أو الهوامش المائلة)
        return float(np.median(angles))

    # خطة بديلة (Fallback) باستخدام minAreaRect على بكسلات الحبر
    coords = np.column_stack(np.where(thresh > 0))
    if coords.shape[0] < 50:
        return 0.0
    rect = cv2.minAreaRect(coords[:, ::-1].astype(np.float32))
    angle = float(rect[-1])
    if angle < -45.0:
        angle += 90.0
    if abs(angle) > max_angle:
        return 0.0
    return angle


def deskew_image(
    img: np.ndarray, max_angle: float = 15.0, min_apply_angle: float = 0.25
) -> tuple[np.ndarray, float]:
    """تصحيح ميل الصورة وإرجاع الصورة المعدلة وزاوية التصحيح المطبقة."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    angle = estimate_skew_angle(gray, max_angle=max_angle)

    if abs(angle) < min_apply_angle:
        return img, 0.0

    h, w = img.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    # حساب الأبعاد الجديدة بحيث لا تُقتطع زوايا الصفحة بعد التدوير
    cos_a = abs(rot_matrix[0, 0])
    sin_a = abs(rot_matrix[0, 1])
    new_w = int(np.ceil((h * sin_a) + (w * cos_a)))
    new_h = int(np.ceil((h * cos_a) + (w * sin_a)))

    rot_matrix[0, 2] += (new_w / 2.0) - center[0]
    rot_matrix[1, 2] += (new_h / 2.0) - center[1]

    # تعبئة الخلفية الناتجة عن التدوير بلون أبيض/فاتح قريب من الورق
    border_val = int(np.percentile(gray, 90))
    rotated = cv2.warpAffine(
        img,
        rot_matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(border_val, border_val, border_val),
    )
    return rotated, round(angle, 2)


def segment_page_into_lines(
    image_path: Path,
    out_dir: Path,
    save_deskewed_pages: bool = False,
    min_line_height: int = 22,
    max_line_height_ratio: float = 0.25,
    min_line_width: int = 60,
    min_ink_ratio: float = 0.015,
    max_ink_ratio: float = 0.65,
    min_sharpness: float = 25.0,
    pad_y: int = 8,
    pad_x: int = 10,
) -> list[dict]:
    """تصحيح ميل الصفحة ثم تقسيمها إلى أسطر وتصفية القصاصات غير الصالحة."""
    raw_img = cv2.imread(str(image_path))
    if raw_img is None:
        print(f"[تحذير] تعذر قراءة الصورة: {image_path}")
        return []

    img, skew_angle = deskew_image(raw_img)

    lines_dir = out_dir / "lines"
    rejected_dir = out_dir / "rejected"
    lines_dir.mkdir(parents=True, exist_ok=True)
    rejected_dir.mkdir(parents=True, exist_ok=True)

    if save_deskewed_pages:
        deskew_dir = out_dir / "deskewed_pages"
        deskew_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(deskew_dir / f"{image_path.stem}_deskewed.png"), img)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    max_line_height = int(h * max_line_height_ratio)

    # 1. إزالة ضجيج خفيف وتطبيق عتبة تكيفية لإبراز الحبر بغض النظر عن إضاءة السكانر
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=25,
        C=12,
    )

    # 2. وصل الحروف والكلمات أفقياً لتكوين كتل تمثل السطر الواحد
    kernel_w = max(25, w // 35)
    connect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    dilated = cv2.dilate(thresh, connect_kernel, iterations=1)

    # 3. استخراج الكتل وترتيبها من الأعلى للأسفل
    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bh < min_line_height or bh > max_line_height or bw < min_line_width:
            continue
        boxes.append((x, y, bw, bh))

    boxes.sort(key=lambda b: b[1])

    records = []
    valid_idx = 0

    for idx, (x, y, bw, bh) in enumerate(boxes):
        y1 = max(0, y - pad_y)
        y2 = min(h, y + bh + pad_y)
        x1 = max(0, x - pad_x)
        x2 = min(w, x + bw + pad_x)

        crop_color = img[y1:y2, x1:x2]
        crop_gray = gray[y1:y2, x1:x2]
        crop_bin = thresh[y1:y2, x1:x2]

        ratio = ink_ratio(crop_bin)
        sharp = compute_sharpness(crop_gray)

        reason = None
        if crop_color.size == 0:
            reason = "empty_crop"
        elif ratio < min_ink_ratio:
            reason = f"low_ink({ratio:.3f})"
        elif ratio > max_ink_ratio:
            reason = f"high_ink_or_border({ratio:.3f})"
        elif sharp < min_sharpness:
            reason = f"blurry({sharp:.1f})"

        stem = image_path.stem
        if reason:
            rej_name = f"{stem}_rej_{idx:03d}_{reason.split('(')[0]}.png"
            cv2.imwrite(str(rejected_dir / rej_name), crop_color)
            records.append(
                {
                    "status": "rejected",
                    "source_page": image_path.name,
                    "skew_angle_deg": skew_angle,
                    "output_file": str(Path("rejected") / rej_name),
                    "ink_ratio": round(ratio, 4),
                    "sharpness": round(sharp, 2),
                    "reason": reason,
                    "text": "",
                }
            )
        else:
            valid_idx += 1
            out_name = f"{stem}_line_{valid_idx:03d}.png"
            cv2.imwrite(str(lines_dir / out_name), crop_color)
            records.append(
                {
                    "status": "accepted",
                    "source_page": image_path.name,
                    "skew_angle_deg": skew_angle,
                    "output_file": str(Path("lines") / out_name),
                    "ink_ratio": round(ratio, 4),
                    "sharpness": round(sharp, 2),
                    "reason": "ok",
                    "text": "",
                }
            )

    return records


def process_folder(
    input_folder: str, output_folder: str, save_deskewed_pages: bool = False
) -> None:
    in_path = Path(input_folder)
    out_path = Path(output_folder)
    out_path.mkdir(parents=True, exist_ok=True)

    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
    pages = sorted(
        [p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in exts]
    )

    all_records = []
    for page in pages:
        print(f"معالجة الصفحة: {page.name}")
        all_records.extend(
            segment_page_into_lines(
                page, out_path, save_deskewed_pages=save_deskewed_pages
            )
        )

    csv_path = out_path / "dataset_lines.csv"
    fieldnames = [
        "status",
        "source_page",
        "skew_angle_deg",
        "output_file",
        "ink_ratio",
        "sharpness",
        "reason",
        "text",
    ]
    with open(csv_path, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    accepted_count = sum(1 for r in all_records if r["status"] == "accepted")
    rejected_count = sum(1 for r in all_records if r["status"] == "rejected")
    print(f"تم الانتهاء: {accepted_count} سطر مقبول | {rejected_count} مستبعد.")
    print(f"ملف البيانات: {csv_path}")


if __name__ == "__main__":
    process_folder(
        input_folder="./scanned_pages",
        output_folder="./ocr_line_dataset",
        save_deskewed_pages=False,  # اجعلها True إذا أردت مراجعة الصفحات بعد تعديل الميل
    )