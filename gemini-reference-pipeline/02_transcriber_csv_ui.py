# [مستخرج من محادثة Gemini بتاريخ 2026-12-01 — كود مرجعي غير مُختبَر
# راجعه وشغّل اختباراته على عينة صغيرة قبل أي استخدام إنتاجي.

import csv
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk


class LineTranscriberApp:
    def __init__(self, root: tk.Tk, csv_path: Path):
        self.root = root
        self.root.title("مفرّغ نصوص الأسطر - OCR Line Transcriber")
        self.root.geometry("960x480")

        self.csv_path = csv_path
        self.base_dir = csv_path.parent
        self.fieldnames: list[str] = []
        self.rows: list[dict] = []
        self.accepted_indices: list[int] = []
        self.current_pos: int = 0
        self.tk_img: ImageTk.PhotoImage | None = None

        self._load_csv()
        self._build_ui()
        self._bind_shortcuts()

        if self.accepted_indices:
            self._jump_to_first_untranscribed()
            self._display_current()
        else:
            messagebox.showwarning(
                "تنبيه", "لا توجد أسطر بحالة (accepted) في ملف CSV المحدد."
            )

    def _load_csv(self) -> None:
        with open(self.csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            self.fieldnames = list(reader.fieldnames or [])
            if "text" not in self.fieldnames:
                self.fieldnames.append("text")
            for row in reader:
                row.setdefault("text", "")
                self.rows.append(row)

        self.accepted_indices = [
            idx for idx, r in enumerate(self.rows) if r.get("status") == "accepted"
        ]

    def _save_csv(self) -> None:
        tmp_path = self.csv_path.with_suffix(".csv.tmp")
        with open(tmp_path, mode="w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writeheader()
            writer.writerows(self.rows)
        tmp_path.replace(self.csv_path)

    def _jump_to_first_untranscribed(self) -> None:
        for pos, row_idx in enumerate(self.accepted_indices):
            if not (self.rows[row_idx].get("text") or "").strip():
                self.current_pos = pos
                return
        self.current_pos = 0

    def _build_ui(self) -> None:
        main_frame = ttk.Frame(self.root, padding=14)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # شريط المعلومات والتقدم
        top_frame = ttk.Frame(main_frame)
        top_frame.pack(fill=tk.X, pady=(0, 8))

        self.progress_var = tk.StringVar()
        ttk.Label(
            top_frame, textvariable=self.progress_var, font=("DejaVu Sans", 11, "bold")
        ).pack(side=tk.LEFT)

        self.meta_var = tk.StringVar()
        ttk.Label(top_frame, textvariable=self.meta_var, font=("DejaVu Sans", 10)).pack(
            side=tk.RIGHT
        )

        # إطار عرض صورة السطر
        img_frame = ttk.LabelFrame(main_frame, text="صورة السطر", padding=10)
        img_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        self.img_label = ttk.Label(img_frame, anchor="center")
        self.img_label.pack(fill=tk.BOTH, expand=True)

        # حقل إدخال التفريغ النصي
        entry_frame = ttk.LabelFrame(
            main_frame, text="النص المقابل (Enter للحفظ والانتقال للتالي)", padding=10
        )
        entry_frame.pack(fill=tk.X, pady=(0, 10))

        self.text_var = tk.StringVar()
        self.entry = ttk.Entry(
            entry_frame,
            textvariable=self.text_var,
            font=("DejaVu Sans", 15),
            justify="right",
        )
        self.entry.pack(fill=tk.X, ipady=6)
        self.entry.focus_set()

        # أزرار التحكم
        btn_frame = ttk.Frame(main_frame)
        btn_frame.pack(fill=tk.X)

        ttk.Button(btn_frame, text="السابق (Ctrl+Left)", command=self.prev_item).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(btn_frame, text="التالي (Ctrl+Right)", command=self.next_item).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(
            btn_frame, text="تخطي الفارغ التالي", command=self.next_untranscribed
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(
            btn_frame, text="حفظ وتالي (Enter)", command=self.save_and_next
        ).pack(side=tk.RIGHT)
        ttk.Button(
            btn_frame, text="استبعاد السطر (Rejected)", command=self.reject_current
        ).pack(side=tk.RIGHT, padx=(0, 8))

        self.status_var = tk.StringVar(value="جاهز")
        ttk.Label(
            main_frame, textvariable=self.status_var, font=("DejaVu Sans", 9)
        ).pack(anchor="w", pady=(6, 0))

    def _bind_shortcuts(self) -> None:
        self.entry.bind("<Return>", lambda _e: self.save_and_next())
        self.root.bind("<Control-Left>", lambda _e: self.prev_item())
        self.root.bind("<Control-Right>", lambda _e: self.next_item())
        self.root.bind("<Control-s>", lambda _e: self._save_current_only())

    def _display_current(self) -> None:
        if not self.accepted_indices:
            return

        row_idx = self.accepted_indices[self.current_pos]
        row = self.rows[row_idx]

        done_count = sum(
            1
            for i in self.accepted_indices
            if (self.rows[i].get("text") or "").strip()
        )
        total = len(self.accepted_indices)
        self.progress_var.set(
            f"السطر {self.current_pos + 1} من {total}  |  المفرّغ: {done_count}/{total}"
        )
        self.meta_var.set(
            f"الملف: {row.get('output_file', '')}  |  المصدر: {row.get('source_page', '')}"
        )

        self.text_var.set(row.get("text", ""))
        self.entry.selection_range(0, tk.END)
        self.entry.focus_set()

        img_path = self.base_dir / row.get("output_file", "")
        if img_path.exists():
            pil_img = Image.open(img_path).convert("RGB")
            max_w, max_h = 900, 180
            w, h = pil_img.size
            scale = min(max_w / max(w, 1), max_h / max(h, 1), 3.0)
            new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
            pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)
            self.tk_img = ImageTk.PhotoImage(pil_img)
            self.img_label.configure(image=self.tk_img, text="")
        else:
            self.img_label.configure(image="", text=f"الصورة غير موجودة: {img_path}")

    def _save_current_only(self) -> None:
        if not self.accepted_indices:
            return
        row_idx = self.accepted_indices[self.current_pos]
        self.rows[row_idx]["text"] = self.text_var.get().strip()
        self._save_csv()
        self.status_var.set("تم الحفظ تلقائياً في CSV.")

    def save_and_next(self) -> None:
        self._save_current_only()
        if self.current_pos + 1 < len(self.accepted_indices):
            self.current_pos += 1
            self._display_current()
        else:
            self.status_var.set("وصلت إلى آخر سطر مقبول وتم حفظ جميع التعديلات.")

    def next_item(self) -> None:
        if self.current_pos + 1 < len(self.accepted_indices):
            self.current_pos += 1
            self._display_current()

    def prev_item(self) -> None:
        if self.current_pos > 0:
            self.current_pos -= 1
            self._display_current()

    def next_untranscribed(self) -> None:
        total = len(self.accepted_indices)
        for offset in range(1, total + 1):
            candidate = (self.current_pos + offset) % total
            row_idx = self.accepted_indices[candidate]
            if not (self.rows[row_idx].get("text") or "").strip():
                self.current_pos = candidate
                self._display_current()
                self.status_var.set("انتقل إلى أول سطر غير مفرّغ.")
                return
        self.status_var.set("جميع الأسطر المقبولة مفرّغة بالفعل.")

    def reject_current(self) -> None:
        if not self.accepted_indices:
            return
        row_idx = self.accepted_indices[self.current_pos]
        self.rows[row_idx]["status"] = "rejected"
        self.rows[row_idx]["reason"] = "manual_reject_in_ui"
        self._save_csv()

        del self.accepted_indices[self.current_pos]
        if not self.accepted_indices:
            self.img_label.configure(image="", text="لم يتبقَّ أي أسطر مقبولة.")
            self.text_var.set("")
            return

        if self.current_pos >= len(self.accepted_indices):
            self.current_pos = len(self.accepted_indices) - 1
        self._display_current()
        self.status_var.set("تم استبعاد السطر وحفظ التغيير.")


def main() -> None:
    default_csv = Path("./ocr_line_dataset/dataset_lines.csv")
    if default_csv.exists():
        csv_file = default_csv
    else:
        root_tmp = tk.Tk()
        root_tmp.withdraw()
        selected = filedialog.askopenfilename(
            title="اختر ملف dataset_lines.csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        root_tmp.destroy()
        if not selected:
            return
        csv_file = Path(selected)

    root = tk.Tk()
    LineTranscriberApp(root, csv_file)
    root.mainloop()


if __name__ == "__main__":
    main()