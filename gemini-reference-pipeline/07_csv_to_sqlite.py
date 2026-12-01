# [مستخرج من محادثة Gemini بتاريخ 2026-12-01 — كود مرجعي غير مُختبَر
# راجعه وشغّل اختباراته على عينة صغيرة قبل أي استخدام إنتاجي.

import csv
from pathlib import Path
import sqlite3


def _to_bool_int(val: str | None) -> int:
    if val is None:
        return 0
    return 1 if str(val).strip().upper() in {"TRUE", "1", "YES", "✓", "✔"} else 0


def csv_to_sqlite_ocr_review(
    csv_path: Path,
    db_path: Path,
    replace_existing: bool = False,
) -> Path:
    """
    تحويل ملف mobidb_ocr_review.csv إلى قاعدة بيانات SQLite منظمة
    مع فهارس بحث، جدول FTS5 للنصوص، ومشغلات (Triggers) للمزامنة التلقائية.
    """
    csv_path = Path(csv_path)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    if replace_existing and db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA journal_mode = WAL;")
        cur.execute("PRAGMA synchronous = NORMAL;")
        cur.execute("PRAGMA foreign_keys = ON;")

        # 1. الجدول الرئيسي المنظم
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS ocr_lines (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                line_id TEXT UNIQUE NOT NULL,
                line_image TEXT NOT NULL,
                ocr_text TEXT NOT NULL DEFAULT '',
                corrected_text TEXT NOT NULL DEFAULT '',
                effective_text TEXT GENERATED ALWAYS AS (
                    CASE
                        WHEN TRIM(corrected_text) <> '' THEN TRIM(corrected_text)
                        ELSE TRIM(ocr_text)
                    END
                ) STORED,
                is_verified INTEGER NOT NULL DEFAULT 0 CHECK (is_verified IN (0, 1)),
                crop_status TEXT NOT NULL DEFAULT 'ok' CHECK (crop_status IN ('ok', 'bad_crop', 'need_resegment')),
                is_handwritten INTEGER NOT NULL DEFAULT 1 CHECK (is_handwritten IN (0, 1)),
                difficulty TEXT NOT NULL DEFAULT 'medium' CHECK (difficulty IN ('easy', 'medium', 'hard')),
                reviewer_notes TEXT NOT NULL DEFAULT '',
                source_page TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
            );
            """
        )

        # 2. فهارس قياسية لتسريع الفرز واستعلامات قوائم المراجعة
        cur.execute("CREATE INDEX IF NOT EXISTS idx_ocr_verified ON ocr_lines(is_verified, id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_ocr_crop_status ON ocr_lines(crop_status, is_verified);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_ocr_difficulty ON ocr_lines(difficulty);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_ocr_source_page ON ocr_lines(source_page);")
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_ocr_review_queue
            ON ocr_lines(is_verified, crop_status, id)
            WHERE is_verified = 0 AND crop_status = 'ok';
            """
        )

        # 3. جدول FTS5 للبحث النصي السريع في النصوص المفرّغة والمصححة والملاحظات
        cur.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS ocr_lines_fts USING fts5(
                line_id UNINDEXED,
                ocr_text,
                corrected_text,
                reviewer_notes,
                content='ocr_lines',
                content_rowid='id',
                tokenize='unicode61 remove_diacritics 2'
            );
            """
        )

        # 4. مشغلات (Triggers) لإبقاء FTS5 متطابقاً مع جدول ocr_lines تلقائياً
        cur.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_ocr_lines_ai AFTER INSERT ON ocr_lines BEGIN
                INSERT INTO ocr_lines_fts(rowid, line_id, ocr_text, corrected_text, reviewer_notes)
                VALUES (new.id, new.line_id, new.ocr_text, new.corrected_text, new.reviewer_notes);
            END;
            """
        )
        cur.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_ocr_lines_ad AFTER DELETE ON ocr_lines BEGIN
                INSERT INTO ocr_lines_fts(ocr_lines_fts, rowid, line_id, ocr_text, corrected_text, reviewer_notes)
                VALUES ('delete', old.id, old.line_id, old.ocr_text, old.corrected_text, old.reviewer_notes);
            END;
            """
        )
        cur.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_ocr_lines_au AFTER UPDATE OF ocr_text, corrected_text, reviewer_notes ON ocr_lines BEGIN
                INSERT INTO ocr_lines_fts(ocr_lines_fts, rowid, line_id, ocr_text, corrected_text, reviewer_notes)
                VALUES ('delete', old.id, old.line_id, old.ocr_text, old.corrected_text, old.reviewer_notes);
                INSERT INTO ocr_lines_fts(rowid, line_id, ocr_text, corrected_text, reviewer_notes)
                VALUES (new.id, new.line_id, new.ocr_text, new.corrected_text, new.reviewer_notes);
            END;
            """
        )

        # 5. قراءة CSV وإدراج/تحديث السجلات (Upsert)
        rows_to_upsert: list[tuple] = []
        with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, start=1):
                line_id = (row.get("line_id") or "").strip() or f"L{idx:05d}"
                line_image = (row.get("line_image") or "").strip()
                if not line_image:
                    continue

                ocr_text = " ".join((row.get("ocr_text") or "").strip().split())
                corrected_text = " ".join((row.get("corrected_text") or "").strip().split())
                is_verified = _to_bool_int(row.get("is_verified"))

                raw_crop = (row.get("crop_status") or "ok").strip().lower()
                crop_status = (
                    raw_crop
                    if raw_crop in {"ok", "bad_crop", "need_resegment"}
                    else "ok"
                )

                is_handwritten = _to_bool_int(row.get("is_handwritten", "TRUE"))

                raw_diff = (row.get("difficulty") or "medium").strip().lower()
                difficulty = raw_diff if raw_diff in {"easy", "medium", "hard"} else "medium"

                reviewer_notes = (row.get("reviewer_notes") or "").strip()
                source_page = (row.get("source_page") or "").strip()

                rows_to_upsert.append(
                    (
                        line_id,
                        line_image,
                        ocr_text,
                        corrected_text,
                        is_verified,
                        crop_status,
                        is_handwritten,
                        difficulty,
                        reviewer_notes,
                        source_page,
                    )
                )

        cur.executemany(
            """
            INSERT INTO ocr_lines (
                line_id, line_image, ocr_text, corrected_text,
                is_verified, crop_status, is_handwritten, difficulty,
                reviewer_notes, source_page
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(line_id) DO UPDATE SET
                line_image = excluded.line_image,
                ocr_text = excluded.ocr_text,
                corrected_text = excluded.corrected_text,
                is_verified = excluded.is_verified,
                crop_status = excluded.crop_status,
                is_handwritten = excluded.is_handwritten,
                difficulty = excluded.difficulty,
                reviewer_notes = excluded.reviewer_notes,
                source_page = excluded.source_page,
                updated_at = datetime('now', 'localtime');
            """,
            rows_to_upsert,
        )

        # إعادة بناء فهرس FTS5 لضمان التطابق الكامل بعد الاستيراد الدفعي
        cur.execute("INSERT INTO ocr_lines_fts(ocr_lines_fts) VALUES('rebuild');")
        conn.commit()

        total_rows = cur.execute("SELECT COUNT(*) FROM ocr_lines;").fetchone()[0]
        verified_rows = cur.execute(
            "SELECT COUNT(*) FROM ocr_lines WHERE is_verified = 1;"
        ).fetchone()[0]
        print(f"تم حفظ {total_rows} سطراً في قاعدة البيانات: {db_path}")
        print(f"الأسطر المراجعة (is_verified = 1): {verified_rows}/{total_rows}")

    finally:
        conn.close()

    return db_path


def get_next_unverified_line(db_path: Path, crop_status: str = "ok") -> dict | None:
    """جلب السطر التالي غير المراجَع بسرعة باستخدام الفهرس الجزئي."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            """
            SELECT id, line_id, line_image, ocr_text, corrected_text,
                   effective_text, difficulty, reviewer_notes, source_page
            FROM ocr_lines
            WHERE is_verified = 0 AND crop_status = ?
            ORDER BY id ASC
            LIMIT 1;
            """,
            (crop_status,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def search_lines_fts(db_path: Path, query: str, limit: int = 30) -> list[dict]:
    """بحث سريع عبر FTS5 في النصوص والملاحظات."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT o.line_id, o.line_image, o.effective_text, o.is_verified,
                   o.crop_status, o.difficulty, o.reviewer_notes
            FROM ocr_lines_fts f
            JOIN ocr_lines o ON o.id = f.rowid
            WHERE ocr_lines_fts MATCH ?
            ORDER BY bm25(ocr_lines_fts)
            LIMIT ?;
            """,
            (query, limit),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


if __name__ == "__main__":
    base = Path("./ocr_line_dataset/mobidb_export")
    csv_file = base / "mobidb_ocr_review.csv"
    sqlite_file = base / "ocr_review.sqlite"

    # تحويل CSV إلى SQLite
    # csv_to_sqlite_ocr_review(csv_file, sqlite_file, replace_existing=False)

    # مثال استعلام فوري لصف المراجعة التالي أو البحث النصي:
    # print(get_next_unverified_line(sqlite_file))
    # print(search_lines_fts(sqlite_file, "عظم OR مفصل"))