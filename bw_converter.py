"""
برنامج تحويل مجموعة صور إلى أبيض وأسود (Grayscale)
يعتمد على tkinter (واجهة) و Pillow (معالجة الصور)

طريقة التشغيل:
    python bw_converter.py

المتطلبات:
    pip install pillow
"""

import os
import threading
from tkinter import Tk, filedialog, messagebox
from tkinter import ttk

import numpy as np
import cv2
from PIL import Image

SUPPORTED_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")


class BWConverterApp:
    def __init__(self, root):
        self.root = root
        self.root.title("محول الصور - أبيض وأسود")
        self.root.geometry("480x320")
        self.root.resizable(False, False)

        self.image_paths = []
        self.output_folder = None

        self._build_ui()

    def _build_ui(self):
        title = ttk.Label(
            self.root, text="تحويل مجموعة صور إلى أبيض وأسود",
            font=("Arial", 14, "bold")
        )
        title.pack(pady=15)

        btn_select = ttk.Button(
            self.root, text="اختيار الصور", command=self.select_images
        )
        btn_select.pack(pady=5)

        self.lbl_count = ttk.Label(self.root, text="لم يتم اختيار أي صورة بعد")
        self.lbl_count.pack(pady=5)

        # اختيار وضع التحويل
        self.mode_frame = ttk.LabelFrame(self.root, text="نوع التحويل")
        self.mode_frame.pack(pady=10, fill="x", padx=20)

        self.mode_var = ttk.Combobox(
            self.mode_frame,
            values=[
                "تدرج رمادي (Grayscale)",
                "أبيض وأسود - عتبة ثابتة (Threshold)",
                "أبيض وأسود - عتبة تكيفية (Adaptive) - أفضل للرسومات الممسوحة",
            ],
            state="readonly",
        )
        self.mode_var.current(0)
        self.mode_var.pack(pady=8, padx=10, fill="x")

        btn_convert = ttk.Button(
            self.root, text="تحويل وحفظ", command=self.start_conversion
        )
        btn_convert.pack(pady=15)

        self.progress = ttk.Progressbar(self.root, length=400, mode="determinate")
        self.progress.pack(pady=5)

        self.lbl_status = ttk.Label(self.root, text="")
        self.lbl_status.pack(pady=5)

    def select_images(self):
        paths = filedialog.askopenfilenames(
            title="اختر الصور",
            filetypes=[("Image files", " ".join(f"*{ext}" for ext in SUPPORTED_EXT))],
        )
        if paths:
            self.image_paths = list(paths)
            self.lbl_count.config(text=f"تم اختيار {len(self.image_paths)} صورة")

    def start_conversion(self):
        if not self.image_paths:
            messagebox.showwarning("تنبيه", "لازم تختار صور أولاً")
            return

        # اختيار مجلد الحفظ
        default_dir = os.path.dirname(self.image_paths[0])
        out_dir = filedialog.askdirectory(
            title="اختر مجلد حفظ الصور المحولة", initialdir=default_dir
        )
        if not out_dir:
            return
        self.output_folder = out_dir

        threading.Thread(target=self.convert_images, daemon=True).start()

    def _adaptive_bw(self, path):
        """
        تحويل صورة إلى أبيض وأسود باستخدام عتبة تكيفية (Adaptive Threshold).
        هذا الأسلوب يتعامل بشكل جيد مع الإضاءة غير المتساوية والظلال،
        مناسب جدًا للرسومات الهندسية الممسوحة ضوئيًا أو المصورة بالكاميرا.
        """
        # قراءة الصورة بدعم المسارات العربية
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)

        # تقليل التشويش قبل التحويل
        denoised = cv2.fastNlMeansDenoising(img, h=10)

        # موازنة الإضاءة لتقليل تأثير الظل
        blurred = cv2.GaussianBlur(denoised, (0, 0), sigmaX=25)
        normalized = cv2.divide(denoised, blurred, scale=255)

        # عتبة تكيفية محلية بدل عتبة ثابتة
        bw = cv2.adaptiveThreshold(
            normalized,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=35,
            C=10,
        )
        return bw

    def convert_images(self):
        mode = self.mode_var.get()
        total = len(self.image_paths)
        self.progress["maximum"] = total
        self.progress["value"] = 0

        errors = []
        for i, path in enumerate(self.image_paths, start=1):
            try:
                filename = os.path.basename(path)
                name, ext = os.path.splitext(filename)
                out_path = os.path.join(self.output_folder, f"{name}_bw{ext}")

                if "Adaptive" in mode:
                    result = self._adaptive_bw(path)
                    cv2.imwrite(out_path, result)
                elif "ثابتة" in mode:
                    img = Image.open(path).convert("L")
                    img = img.point(lambda p: 255 if p > 128 else 0, mode="1")
                    img.save(out_path)
                else:
                    img = Image.open(path).convert("L")
                    img.save(out_path)

            except Exception as e:
                errors.append(f"{os.path.basename(path)}: {e}")

            self.progress["value"] = i
            self.lbl_status.config(text=f"جاري التحويل... {i}/{total}")
            self.root.update_idletasks()

        if errors:
            self.lbl_status.config(text="انتهى التحويل مع بعض الأخطاء")
            messagebox.showerror("أخطاء", "\n".join(errors))
        else:
            self.lbl_status.config(text="تم التحويل بنجاح ✅")
            messagebox.showinfo(
                "تم", f"تم تحويل {total} صورة وحفظها في:\n{self.output_folder}"
            )


if __name__ == "__main__":
    root = Tk()
    app = BWConverterApp(root)
    root.mainloop()