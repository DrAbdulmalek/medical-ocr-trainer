# [مستخرج من محادثة Gemini بتاريخ 2026-12-01 — كود مرجعي غير مُختبَر
# راجعه وشغّل اختباراته على عينة صغيرة قبل أي استخدام إنتاجي.

from pathlib import Path
import sqlite3
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk


class SQLiteLineTranscriberApp:
    def __init__(self, root: tk.Tk, db_path: Path, images_root: Path | None = None):
        self.root = root
        self.root.title("مفرّغ نصوص الأسطر - SQLite Direct")
        self.root.geometry("1020x540")

        self.db_path = Path(db_path)
        # افتراضياً نبحث عن الصور في mobidb_images أو في المجلد الأب لقاعدة البيانات
        if images_root is not None:
            self.images_root = Path(images_root)
        elif (self.db_path.parent / "mobidb_images").exists():
            self.images_root = self.db_path.parent / "mobidb_images"
        else:
            self.images_root = self.db_path.parent

        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode = WAL;")

        self.row_ids: list[int] = []
        self.current_pos: int = 0
        self.tk_img: ImageTk.PhotoImage | None = None

        self._build_ui()
        self._bind_shortcuts()
        self._reload_ids(keep_current_id=None)

        if self.row_ids:
            self._jump_to_first_unverified()
            self._display_current()
        else:
            messagebox.showwarning(
                "تنبيه", "لا توجد سجلات تطابق الفلتر الحالي في قاعدة البيانات."
            )

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self) -> None:
        try:
            self.conn.commit()
            self.conn.close()
        finally:
            self.root.destroy()

    def _reload_ids(self, keep_current_id: int | None = None) -> None:
        mode = self.filter_var.get() if hasattr(self, "filter_var") else "all"
        where_clauses: list[str] = []
        params: list = []

        if mode == "unverified_ok":
            where_clauses.append("is_verified = 0 AND crop_status = 'ok'")
        elif mode == "bad_or_reseg":
            where_clauses.append("crop_status IN ('bad_crop', 'need_resegment')")

        sql = "SELECT id FROM ocr_lines"
        if where_clauses:
            sql += " WHERE " + " AND ".join(where_clauses)
        sql += " ORDER BY id ASC;"

        rows = self.conn.execute(sql, params).fetchall()
        self.row_ids = [int(r["id"]) for r in rows]

        if not self.row_ids:
            self.current_pos = 0
            return

        if keep_current_id is not None and keep_current_id in self.row_ids:
            self.current_pos = self.row_ids.index(keep_current_id)
        else:
            self.current_pos = min(self.current_pos, len(self.row_ids) - 1)

    def _jump_to_first_unverified(self) -> None:
        for pos, rid in enumerate(self.row_ids):
            r = self.conn.execute(
                "SELECT is_verified FROM ocr_lines WHERE id = ?;", (rid,)
            ).fetchone()
            if r and int(r["is_verified"]) == 0:
                self.current_pos = pos
                return
        self.current_pos = 0

    def _resolve_image_path(self, raw_img: str) -> Path:
        p = Path(raw_img.strip().lstrip("/\\"))
        if p.is_absolute() and p.exists():
            return p
        candidate1 = self.images_root / p.name
        if candidate1.exists():
            return candidate1
        candidate2 = self.db_path.parent / p
        if candidate2.exists():
            return candidate2
        return candidate1

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=14)
        main.pack(fill=tk.BOTH, expand=True)

        # الصف العلوي: تقدم العمل + الفلترة
        top = ttk.Frame(main)
        top.pack(fill=tk.X, pady=(0, 8))

        self.progress_var = tk.StringVar()
        ttk.Label(
            top, textvariable=self.progress_var, font=("DejaVu Sans", 11, "bold")
        ).pack(side=tk.LEFT)

        self.filter_var = tk.StringVar(value="all")
        filter_box = ttk.Combobox(
            top,
            textvariable=self.filter_var,
            state="readonly",
            width=22,
            values=["all", "unverified_ok", "bad_or_reseg"],
        )
        filter_box.pack(side=tk.RIGHT)
        filter_box.bind("<<ComboboxSelected>>", lambda _e: self._on_filter_change())
        ttk.Label(top, text="الفلتر:").pack(side=tk.RIGHT, padx=(0, 6))

        self.meta_var = tk.StringVar()
        ttk.Label(top, textvariable=self.meta_var, font=("DejaVu Sans", 9)).pack(
            side=tk.RIGHT, padx=(0, 14)
        )

        # منطقة الصورة
        img_box = ttk.LabelFrame(main, text="صورة السطر", padding=10)
        img_box.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        self.img_label = ttk.Label(img_box, anchor="center")
        self.img_label.pack(fill=tk.BOTH, expand=True)

        # منطقة النص والخيارات
        edit_box = ttk.LabelFrame(
            main, text="النص المقابل / التصحيح (Enter للحفظ والانتقال للتالي)", padding=10
        )
        edit_box.pack(fill=tk.X, pady=(0, 10))

        self.text_var = tk.StringVar()
        self.entry = ttk.Entry(
            edit_box,
            textvariable=self.text_var,
            font=("DejaVu Sans", 15),
            justify="right",
        )
        self.entry.pack(fill=tk.X, ipady=6, pady=(0, 8))
        self.entry.focus_set()

        opts_row = ttk.Frame(edit_box)
        opts_row.pack(fill=tk.X)

        self.verified_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            opts_row, text="انتهى التصحيح (Verified)", variable=self.verified_var
        ).pack(side=tk.LEFT)

        ttk.Label(opts_row, text="حالة القص:").pack(side=tk.LEFT, padx=(18, 6))
        self.crop_var = tk.StringVar(value="ok")
        ttk.Combobox(
            opts_row,
            textvariable=self.crop_var,
            state="readonly",
            width=15,
            values=["ok", "bad_crop", "need_resegment"],
        ).pack(side=tk.LEFT)

        ttk.Label(opts_row, text="الصعوبة:").pack(side=tk.LEFT, padx=(18, 6))
        self.diff_var = tk.StringVar(value="medium")
        ttk.Combobox(
            opts_row,
            textvariable=self.diff_var,
            state="readonly",
            width=10,
            values=["easy", "medium", "hard"],
        ).pack(side=tk.LEFT)

        ttk.Label(opts_row, text="ملاحظات:").pack(side=tk.LEFT, padx=(18, 6))
        self.notes_var = tk.StringVar()
        ttk.Entry(opts_row, textvariable=self.notes_var, width=26).pack(
            side=tk.LEFT, fill=tk.X, expand=True
        )

        # أزرار التنقل والحفظ
        btns = ttk.Frame(main)
        btns.pack(fill=tk.X)

        ttk.Button(btns, text="السابق (Ctrl+Left)", command=self.prev_item).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(btns, text="التالي (Ctrl+Right)", command=self.next_item).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(
            btns, text="غير المراجَع التالي", command=self.next_unverified
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(btns, text="حفظ وتالي (Enter)", command=self.save_and_next).pack(
            side=tk.RIGHT
        )
        ttk.Button(btns, text="حفظ فقط (Ctrl+S)", command=self.save_current).pack(
            side=tk.RIGHT, padx=(0, 8)
        )

        self.status_var = tk.StringVar(value="متصل بقاعدة البيانات SQLite")
        ttk.Label(main, textvariable=self.status_var, font=("DejaVu Sans", 9)).pack(
            anchor="w", pady=(6, 0)
        )

    def _bind_shortcuts(self) -> None:
        self.entry.bind("<Return>", lambda _e: self.save_and_next())
        self.root.bind("<Control-Left>", lambda _e: self.prev_item())
        self.root.bind("<Control-Right>", lambda _e: self.next_item())
        self.root.bind("<Control-s>", lambda _e: self.save_current())

    def _on_filter_change(self) -> None:
        cur_id = self.row_ids[self.current_pos] if self.row_ids else None
        self._reload_ids(keep_current_id=cur_id)
        if self.row_ids:
            self._display_current()
        else:
            self.img_label.configure(image="", text="لا توجد سجلات لهذا الفلتر.")
            self.text_var.set("")

    def _display_current(self) -> None:
        if not self.row_ids:
            return

        rid = self.row_ids[self.current_pos]
        row = self.conn.execute(
            "SELECT * FROM ocr_lines WHERE id = ?;", (rid,)
        ).fetchone()
        if not row:
            return

        total_db, verified_db = self.conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(is_verified), 0) FROM ocr_lines;"
        ).fetchone()

        self.progress_var.set(
            f"الفلتر: {self.current_pos + 1}/{len(self.row_ids)}  |  "
            f"إجمالي المراجَع في القاعدة: {verified_db}/{total_db}"
        )
        self.meta_var.set(
            f"ID: {row['line_id']}  |  الصورة: {row['line_image']}  |  الصفحة: {row['source_page']}"
        )

        # نعرض النص المصحح إن وجد، وإلا النص الأولي من OCR
        display_txt = (row["corrected_text"] or "").strip() or (row["ocr_text"] or "").strip()
        self.text_var.set(display_txt)
        self.entry.selection_range(0, tk.END)
        self.entry.focus_set()

        self.verified_var.set(bool(row["is_verified"]))
        self.crop_var.set(row["crop_status"] or "ok")
        self.diff_var.set(row["difficulty"] or "medium")
        self.notes_var.set(row["reviewer_notes"] or "")

        img_path = self._resolve_image_path(row["line_image"] or "")
        if img_path.exists():
            pil_img = Image.open(img_path).convert("RGB")
            max_w, max_h = 960, 200
            w, h = pil_img.size
            scale = min(max_w / max(w, 1), max_h / max(h, 1), 3.0)
            new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
            pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
            self.tk_img = ImageTk.PhotoImage(pil_img)
            self.img_label.configure(image=self.tk_img, text="")
        else:
            self.img_label.configure(image="", text=f"الصورة غير موجودة: {img_path}")

    def save_current(self) -> None:
        if not self.row_ids:
            return

        rid = self.row_ids[self.current_pos]
        entered_text = " ".join(self.text_var.get().strip().split())
        is_ver = 1 if self.verified_var.get() else 0
        crop_st = self.crop_var.get() or "ok"
        diff = self.diff_var.get() or "medium"
        notes = self.notes_var.get().strip()

        row = self.conn.execute(
            "SELECT ocr_text, corrected_text FROM ocr_lines WHERE id = ?;", (rid,)
        ).fetchone()
        orig_ocr = (row["ocr_text"] or "").strip() if row else ""

        # إذا كان ocr_text فارغاً نضع النص فيه، وإلا نخزن التعديل في corrected_text
        if not orig_ocr:
            new_ocr_text = entered_text
            new_corrected_text = ""
        else:
            new_ocr_text = orig_ocr
            new_corrected_text = "" if entered_text == orig_ocr else entered_text

        self.conn.execute(
            """
            UPDATE ocr_lines
            SET ocr_text = ?,
                corrected_text = ?,
                is_verified = ?,
                crop_status = ?,
                difficulty = ?,
                reviewer_notes = ?,
                updated_at = datetime('now', 'localtime')
            WHERE id = ?;
            """,
            (new_ocr_text, new_corrected_text, is_ver, crop_st, diff, notes, rid),
        )
        self.conn.commit()
        self.status_var.set(f"تم حفظ السطر #{rid} مباشرة في SQLite.")

    def save_and_next(self) -> None:
        self.save_current()
        if self.current_pos + 1 < len(self.row_ids):
            self.current_pos += 1
            self._display_current()
        else:
            self.status_var.set("وصلت إلى آخر سطر في القائمة الحالية وتم الحفظ.")

    def next_item(self) -> None:
        if self.current_pos + 1 < len(self.row_ids):
            self.current_pos += 1
            self._display_current()

    def prev_item(self) -> None:
        if self.current_pos > 0:
            self.current_pos -= 1
            self._display_current()

    def next_unverified(self) -> None:
        if not self.row_ids:
            return
        total = len(self.row_ids)
        for offset in range(1, total + 1):
            cand = (self.current_pos + offset) % total
            rid = self.row_ids[cand]
            r = self.conn.execute(
                "SELECT is_verified FROM ocr_lines WHERE id = ?;", (rid,)
            ).fetchone()
            if r and int(r["is_verified"]) == 0:
                self.current_pos = cand
                self._display_current()
                self.status_var.set("انتقل إلى السطر التالي غير المراجَع.")
                return
        self.status_var.set("لا توجد أسطر غير مراجَعة في القائمة الحالية.")


def main() -> None:
    default_db = Path("./ocr_line_dataset/mobidb_export/ocr_review.sqlite")
    if default_db.exists():
        db_file = default_db
    else:
        root_tmp = tk.Tk()
        root_tmp.withdraw()
        selected = filedialog.askopenfilename(
            title="اختر ملف ocr_review.sqlite",
            filetypes=[("SQLite DB", "*.sqlite *.db"), ("All files", "*.*")],
        )
        root_tmp.destroy()
        if not selected:
            return
        db_file = Path(selected)

    root = tk.Tk()
    SQLiteLineTranscriberApp(root, db_file)
    root.mainloop()


if __name__ == "__main__":
    main()