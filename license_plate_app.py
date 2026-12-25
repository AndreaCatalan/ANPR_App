"""Local plate recognition in one scrollable desktop view."""

import base64
import io
import logging
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, ttk

from PIL import Image, ImageOps, ImageTk

DARK = "#242424"
INK = "#102f26"
GREEN = "#28a745"
PANEL = "#d4edda"
WHITE = "#ffffff"
FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def load_engine():
    import api
    api.initialize_models()
    return api


def rounded(canvas, x, y, w, h, r, fill, outline=""):
    # Repeated corners keep the long edges straight.
    points = [x+r,y, x+w-r,y, x+w,y, x+w,y+r, x+w,y+h-r, x+w,y+h,
              x+w-r,y+h, x+r,y+h, x,y+h, x,y+h-r, x,y+r, x,y]
    return canvas.create_polygon(points, smooth=True, splinesteps=24, fill=fill, outline=outline)


def picker(parent, width, callback):
    menu = ttk.Combobox(parent, state="readonly", width=width)
    menu.bind("<<ComboboxSelected>>", lambda _: callback(menu.current()))
    return menu


class PlateApp:
    def __init__(self, root):
        self.root = root
        root.title("ANPR | Plate recognition")
        root.configure(bg=DARK)
        root.geometry(f"740x{min(1030, root.winfo_screenheight()-95)}")
        root.minsize(660, 540)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.engine = self.photo = self.job = None
        self.files = []
        self.plates = []
        self.selected = self.revision = 0
        self.resize_timer = None
        self.initial_dir = Path(__file__).resolve().parent / "datasets"

        tools = tk.Frame(root, bg=DARK)
        tools.pack(pady=(10, 4))
        ttk.Button(tools, text="Open images", command=self.open_images).pack(side="left")
        ttk.Button(tools, text="Open folder", command=self.open_folder).pack(side="left")
        self.files_list = picker(tools, 19, self.select_image)
        self.files_list.set("Choose an image")
        self.files_list.pack(side="left", padx=6)
        self.method = ttk.Combobox(tools, values=("TrOCR", "VGG19"), state="readonly", width=8)
        self.method.current(0)
        self.method.pack(side="left")

        self.status = tk.Label(root, text="", font=("Helvetica Neue", 12), fg=WHITE,
                               bg=DARK, wraplength=620)
        self.status.pack(pady=(0, 5))
        self.scroll = ttk.Scrollbar(root)
        self.scroll.pack(side="right", fill="y")
        self.page = tk.Canvas(root, bg=DARK, highlightthickness=0, yscrollcommand=self.scroll.set)
        self.page.pack(fill="both", expand=True)
        self.scroll.config(command=self.page.yview)
        self.content = tk.Frame(self.page, bg=DARK)
        self.window = self.page.create_window(0, 0, anchor="n", window=self.content)
        self.content.bind("<Configure>", self.update_scroll)
        self.page.bind("<Configure>", self.resize)
        root.bind("<MouseWheel>", self.wheel)
        root.bind("<Prior>", lambda _: self.page.yview_scroll(-1, "pages"))
        root.bind("<Next>", lambda _: self.page.yview_scroll(1, "pages"))

        self.preview = tk.Canvas(self.content, bg=DARK, width=504, height=280,
                                 highlightthickness=0, cursor="hand2")
        self.preview.pack()
        self.preview.bind("<Button-1>", lambda _: self.open_images())
        self.run = tk.Canvas(self.content, bg=DARK, width=175, height=44, takefocus=True,
                             highlightthickness=0)
        self.run.pack(pady=(23, 31))
        self.run.bind("<Button-1>", lambda _: self.detect())
        self.run.bind("<space>", lambda _: self.detect())
        self.run.bind("<Return>", lambda _: self.detect())
        self.run.bind("<FocusIn>", lambda _: self.update_run())
        self.run.bind("<FocusOut>", lambda _: self.update_run())
        self.details = tk.Canvas(self.content, bg=DARK, width=678, height=614, highlightthickness=0)
        self.actions = tk.Frame(self.content, bg=DARK)
        self.rows = picker(self.actions, 14, self.select_plate)
        self.rows.pack(side="left", padx=6)
        self.copy = ttk.Button(self.actions, text="Copy plate", command=self.copy_plate, state="disabled")
        self.copy.pack(side="left")
        root.bind("<Command-o>", lambda _: self.open_images())
        root.bind("<Command-Return>", lambda _: self.detect())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.redraw()
        self.start_engine()

    def wheel(self, event):
        if not isinstance(event.widget, ttk.Combobox):
            self.page.yview_scroll(-event.delta, "units")

    def update_scroll(self, _=None):
        self.page.configure(scrollregion=(0, 0, self.page.winfo_width(),
                                          self.content.winfo_reqheight()), yscrollincrement=5)

    def resize(self, event):
        self.page.coords(self.window, event.width//2, 0)
        if self.resize_timer:
            self.root.after_cancel(self.resize_timer)
        self.resize_timer = self.root.after(60, self.redraw)

    def message(self, text, error=False):
        self.status.config(text=text, fg="#ffb7a8" if error else "#e2e5e4")

    def start_engine(self):
        self.message("Loading recognition models. First-time downloads can take several minutes.")
        self.job = self.pool.submit(load_engine)
        self.update_run()
        self.root.after(100, self.poll)

    def update_run(self):
        retry = self.engine is None and self.job is None
        self.enabled = retry or (self.photo is not None and self.job is None)
        self.method.config(state="disabled" if self.job else "readonly")
        title = "Retry loading" if retry else "Identify Image"
        if self.job:
            title = "Loading models..." if self.engine is None else "Identifying..."
        self.run.delete("all")
        self.run.configure(cursor="hand2" if self.enabled else "arrow")
        rounded(self.run, 1, 1, 173, 42, 9, "#3498db" if self.enabled else "#40596b",
                WHITE if self.run.focus_get() == self.run else "")
        self.run.create_text(87, 22, text=title, fill=WHITE, font=("Helvetica Neue", 16, "bold"))

    def poll(self):
        if not self.job.done():
            self.root.after(100, self.poll)
            return
        job, self.job = self.job, None
        try:
            if self.engine is None:
                self.engine = job.result()
                if self.engine.trocr_model is None:
                    self.method.configure(values=("VGG19",))
                    self.method.current(0)
                    self.message("VGG19 ready. Reconnect and reopen the app to load TrOCR.")
                else:
                    self.message("Ready. Choose an image and select Identify Image.")
            elif self.pending_revision == self.revision:
                self.show_results(job.result()["detections"])
            elif self.photo:
                self.message("Ready to detect plates in the selected image.")
        except Exception as exc:
            self.redraw()
            logging.exception("Recognition failed")
            action = "Check your connection and retry loading." if self.engine is None else "Try another image."
            self.message(f"{action} {str(exc)[:125]}", True)
        self.update_run()

    def open_images(self):
        paths = filedialog.askopenfilenames(parent=self.root, initialdir=self.initial_dir,
                                            filetypes=[("Images", " ".join("*"+s for s in sorted(FORMATS)))])
        if paths:
            self.set_files([Path(p) for p in paths])

    def open_folder(self):
        folder = filedialog.askdirectory(parent=self.root, initialdir=self.initial_dir)
        if folder:
            try:
                paths = sorted(p for p in Path(folder).rglob("*")
                               if p.suffix.lower() in FORMATS and p.is_file())
            except OSError as exc:
                self.message(str(exc), True)
                return
            self.set_files(paths)

    def set_files(self, paths):
        if not paths:
            self.message("No supported images found. Choose another folder.", True)
            return
        self.files = paths
        self.initial_dir = paths[0].parent
        self.files_list.config(values=[f"{i}   {p.name}" for i, p in enumerate(paths, 1)])
        self.select_image(0)

    def select_image(self, index):
        if not 0 <= index < len(self.files):
            return
        self.page.yview_moveto(0)
        self.files_list.current(index)
        self.revision += 1
        self.photo = None
        self.clear_results()
        try:
            with Image.open(self.files[index]) as image:
                self.photo = ImageOps.exif_transpose(image).convert("RGB")
            if not self.job and self.engine:
                self.message("Ready to detect plates in the selected image.")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            self.message(f"Cannot open this image. {str(exc)[:110]}", True)
        self.redraw()
        self.update_run()

    def detect(self):
        if self.job:
            return
        if self.engine is None:
            self.start_engine()
            return
        if self.photo is None:
            return
        self.clear_results()
        self.redraw()
        self.pending_revision = self.revision
        self.message(f"Reading plates with {self.method.get()}...")
        self.job = self.pool.submit(self.engine.process_image, self.photo,
                                    ocr_method=self.method.get().upper(), visualize=False)
        self.update_run()
        self.root.after(100, self.poll)

    def clear_results(self):
        self.plates = []
        self.rows.config(values=())
        self.rows.set("No plates")
        self.copy.config(state="disabled")

    def show_results(self, plates):
        self.plates = plates
        if not plates:
            self.message("No plates detected. Try a closer or clearer image.")
            self.redraw()
            return
        self.rows.config(values=[f"Plate {i} of {len(plates)}" for i in range(1, len(plates)+1)])
        self.select_plate(0)
        self.root.after_idle(self.reveal_results)

    def reveal_results(self):
        if self.plates:
            self.update_scroll()
            self.page.yview_moveto(1.0)


    def select_plate(self, index):
        if not 0 <= index < len(self.plates):
            return
        self.rows.current(index)
        self.selected = index
        if self.plates[index]["ocr_method"] == "TROCR":
            self.message("TrOCR reading. Characters in the same token share a score. Verify the plate crop.")
        else:
            self.message("VGG19 reading. Verify the text against the plate crop.")
        unreadable = self.plates[index]["plate_text"] == "UNREADABLE"
        self.copy.config(state="disabled" if unreadable else "normal")
        self.redraw()

    def draw_details(self):
        panel = self.details
        panel.delete("all")
        panel.images = []
        if not self.plates:
            self.actions.pack_forget()
            panel.pack_forget()
            return
        plate = self.plates[self.selected]
        items = plate["character_details"]
        width = min(678, max(590, self.page.winfo_width()-36))
        pad = 25
        inner = width-2*pad
        cols = 7 if len(items) == 7 else 6
        rows = max(1, (len(items)+cols-1)//cols)
        height = 614+(rows-1)*124
        panel.configure(width=width, height=height)
        panel.pack()
        self.actions.pack(pady=(12, 20))
        rounded(panel, 1, 1, width-2, height-2, 12, PANEL, GREEN)

        def text(x, y, value, size=13, bold=True, anchor="center"):
            panel.create_text(x, y, text=value, fill=INK, anchor=anchor,
                              font=("Helvetica Neue", size, "bold" if bold else "normal"))

        text(width/2, 42, "Recognition Result", 20)
        metrics = [
            ("PLATE NUMBER", plate["plate_text"]),
            ("DETECTION CONFIDENCE", f"{plate['confidence']:.2%}"),
            ("OCR CONFIDENCE", f"{plate['ocr_confidence']:.2%}"),
            ("CHARACTERS DETECTED", plate["num_characters"]),
            ("READABLE", "Yes" if plate["is_readable"] else "No"),
        ]
        card = (inner-24)/3
        for i, (name, value) in enumerate(metrics):
            x, y = pad+(i%3)*(card+12), 72+(i//3)*81
            rounded(panel, x, y, card, 69, 7, WHITE)
            rounded(panel, x, y, 4, 69, 2, GREEN)
            text(x+16, y+21, name+":", 12 if card >= 190 else 11, anchor="w")
            text(x+16, y+46, value, min(14, int((card-20)*1.4/len(str(value)))), False, "w")

        text(width/2, 258, "Detected Plate:", 16)
        crop = thumbnail(plate["plate_image"], (260, 56))
        panel.images.append(crop)
        rounded(panel, (width-crop.width())/2-10, 283, crop.width()+20, 74, 8, WHITE, GREEN)
        panel.create_image(width/2, 320, image=crop)
        panel.create_line(pad, 389, width-pad, 389, fill=GREEN, width=2)
        text(width/2, 448, "Character Breakdown:", 16)
        if not items:
            text(width/2, 520, "No individual characters found.", 14, False)
        step = (inner+12)/cols
        for i, item in enumerate(items):
            x, y = pad+(i%cols)*step, 476+(i//cols)*124
            tile = step-12
            center = x+tile/2
            rounded(panel, x, y+2, tile, 112, 8, "#c3dfcc")
            rounded(panel, x, y, tile, 112, 8, WHITE)
            rounded(panel, x+8, y+8, tile-16, 40, 4, "#f7f8f9")
            if item["image"]:
                image = thumbnail(item["image"], (int(tile)-18, 40))
                panel.images.append(image)
                panel.create_image(center, y+28, image=image)
            else:
                text(center, y+28, item["character"], 22, False)
            text(center, y+70, item["character"], 16)
            text(center, y+94, f"{item['confidence']:.1%}", 12)
        self.update_scroll()

    def copy_plate(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.plates[self.selected]["plate_text"])
        self.message("Plate copied.")

    def redraw(self):
        canvas = self.preview
        canvas.delete("all")
        if self.photo is None:
            canvas.configure(height=280)
            rounded(canvas, 1, 1, 502, 278, 12, "#303030", "#b9bfc2")
            canvas.create_text(252, 134, text="Choose a vehicle image", fill=WHITE,
                               font=("Helvetica Neue", 19, "bold"))
            canvas.create_text(252, 163, text="Click here to browse your photos",
                               fill="#d1d4d6", font=("Helvetica Neue", 14))
        else:
            fitted = ImageOps.contain(self.photo, (500, 420), Image.Resampling.LANCZOS)
            width, height = fitted.size
            canvas.configure(height=height+4)
            canvas.image = ImageTk.PhotoImage(fitted)
            canvas.create_image(252, 2, anchor="n", image=canvas.image)
            # Mask the corners while leaving the source photo and OCR input untouched.
            left = 252-width/2
            for x, dx in ((left, 1), (left+width, -1)):
                for y, dy in ((2, 1), (height+2, -1)):
                    canvas.create_polygon(x,y, x+11*dx,y, x+4*dx,y+3*dy, x,y+11*dy, fill=DARK)
            edge = rounded(canvas, left-1, 1, width+2, height+2, 12, "", "#e1e3e4")
            canvas.itemconfigure(edge, width=2, dash=(5, 4))
        self.draw_details()

    def close(self):
        if self.resize_timer:
            self.root.after_cancel(self.resize_timer)
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def thumbnail(uri, size):
    with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
        return ImageTk.PhotoImage(ImageOps.contain(image, size, Image.Resampling.LANCZOS))


if __name__ == "__main__":
    window = tk.Tk()
    app = PlateApp(window)
    window.mainloop()
