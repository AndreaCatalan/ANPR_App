"""Single-window desktop client for local plate recognition."""

import base64
import io
import logging
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, ttk

from PIL import Image, ImageOps, ImageTk

INK = "#182721"
MUTED = "#596e66"
PAPER = "#ffffff"
GROUND = "#dfe7e2"
ACCENT = "#098454"
CANVAS = "#f4f7f5"
MINT = "#1ac77a"
FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def load_engine():
    import api
    api.initialize_models()
    return api


def label(parent, text, size=13, color=INK, bold=False, **options):
    widget = tk.Label(parent, text=text, font=("Helvetica Neue", size, "bold" if bold else "normal"),
                      bg=parent["bg"], fg=color, anchor="w", **options)
    widget.pack(fill="x")
    return widget


def picker(parent, width, callback):
    menu = ttk.Combobox(parent, state="readonly", width=width)
    menu.bind("<<ComboboxSelected>>", lambda _: callback(menu.current()))
    return menu


class PlateApp:
    def __init__(self, root):
        self.root = root
        root.title("ANPR   /   Plate reader")
        root.configure(bg=GROUND)
        root.geometry(f"{min(1190, root.winfo_screenwidth()-50)}x{min(760, root.winfo_screenheight()-90)}")
        root.minsize(860, 580)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.engine = self.photo = self.job = None
        self.files = []
        self.plates = []
        self.selected = 0
        self.revision = 0
        self.resize_timer = None
        self.initial_dir = Path(__file__).resolve().parent / "datasets"

        bar = tk.Frame(root, bg=PAPER, padx=20, pady=13)
        bar.pack(fill="x")
        tk.Label(bar, text="ANPR", font=("Helvetica Neue", 21, "bold"), bg=PAPER,
                 fg=ACCENT).pack(side="left")
        tk.Label(bar, text="Plate reader", font=("Helvetica Neue", 18), bg=PAPER,
                 fg=INK).pack(side="left", padx=12)
        self.run = ttk.Button(bar, text="Detect plates", command=self.detect, default="active")
        self.run.pack(side="right", padx=(12, 0))
        self.method = ttk.Combobox(bar, values=("VGG19", "TrOCR"), state="readonly", width=8)
        self.method.current(0)
        self.method.pack(side="right")
        tk.Label(bar, text="OCR", fg=MUTED, bg=PAPER).pack(side="right", padx=6)
        ttk.Button(bar, text="Open folder", command=self.open_folder).pack(side="right", padx=(4, 16))
        ttk.Button(bar, text="Open images", command=self.open_images).pack(side="right")

        footer = tk.Frame(root, bg=PAPER, padx=18, pady=7)
        footer.pack(side="bottom", fill="x")
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=100)
        self.progress.pack(side="right")
        self.status = label(footer, "", color=MUTED, wraplength=680, justify="left")

        body = tk.Frame(root, bg=GROUND)
        body.pack(fill="both", expand=True, pady=1)
        body.columnconfigure(0, weight=61, uniform="split")
        body.columnconfigure(1, weight=39, uniform="split")
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=PAPER, padx=20, pady=16)
        left.grid(row=0, column=0, sticky="nsew")
        right = tk.Frame(body, bg=PAPER, padx=20, pady=16)
        right.grid(row=0, column=1, sticky="nsew", padx=(1, 0))

        library = tk.Frame(left, bg=PAPER)
        library.pack(fill="x", pady=(0, 12))
        self.files_list = picker(library, 26, self.select_image)
        self.files_list.set("Choose an image")
        self.files_list.pack(side="right")
        self.title = label(library, "INPUT IMAGE", 11, MUTED, True)
        self.preview = tk.Canvas(left, width=1, height=1, bg=CANVAS, highlightthickness=0)
        self.preview.pack(fill="both", expand=True)

        heading = tk.Frame(right, bg=PAPER)
        heading.pack(fill="x", pady=(0, 6))
        self.copy = ttk.Button(heading, text="Copy plate", command=self.copy_plate, state="disabled")
        self.copy.pack(side="right")
        self.rows = picker(heading, 13, self.select_plate)
        self.rows.set("No plates")
        self.rows.pack(side="left")
        self.details = tk.Canvas(right, width=1, height=1, bg=PAPER, highlightthickness=0)
        self.details.pack(fill="both", expand=True)
        self.details.bind("<Configure>", self.resize)
        self.preview.bind("<Configure>", self.resize)
        root.bind("<Command-o>", lambda _: self.open_images())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.start_engine()

    def message(self, text, error=False):
        self.status.config(text=text, fg="#ae342c" if error else MUTED)

    def start_engine(self):
        self.message("Loading recognition models. The first download can take several minutes.")
        self.job = self.pool.submit(load_engine)
        self.progress.pack(side="right", before=self.status)
        self.progress.start()
        self.update_run()
        self.root.after(100, self.poll)

    def update_run(self):
        retry = self.engine is None and self.job is None
        enabled = retry or (self.photo is not None and self.job is None)
        self.method.config(state="disabled" if self.job else "readonly")
        self.run.config(text="Retry loading" if retry else "Detect plates",
                        state="normal" if enabled else "disabled")

    def poll(self):
        if not self.job.done():
            self.root.after(100, self.poll)
            return
        job, self.job = self.job, None
        self.progress.stop()
        self.progress.pack_forget()
        try:
            if self.engine is None:
                self.engine = job.result()
                if self.engine.trocr_model is None:
                    self.method.configure(values=("VGG19",))
                    self.method.current(0)
                    self.message("VGG19 ready. Reconnect and reopen the app to load TrOCR.")
                else:
                    self.message("Ready. Choose an image and select Detect plates.")
            elif self.pending_revision == self.revision:
                self.show_results(job.result()["detections"])
            elif self.photo:
                self.message("Ready to detect plates in the selected image.")
        except Exception as exc:
            self.empty_text = "Detection failed"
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
        self.files_list.current(index)
        self.revision += 1
        self.photo = None
        self.clear_results()
        self.title.config(text=f"INPUT IMAGE      {index + 1} / {len(self.files)}")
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
        self.empty_text = "Detecting plates..."
        self.redraw()
        self.pending_revision = self.revision
        self.message(f"Reading plates with {self.method.get()}...")
        self.progress.pack(side="right", before=self.status)
        self.progress.start()
        self.job = self.pool.submit(self.engine.process_image, self.photo,
                                    ocr_method=self.method.get().upper(), visualize=False)
        self.update_run()
        self.root.after(100, self.poll)

    def clear_results(self):
        self.plates = []
        self.rows.config(values=())
        self.rows.set("No plates")
        self.empty_text = "Ready for detection"
        self.copy.config(state="disabled")

    def show_results(self, plates):
        self.plates = plates
        if not plates:
            self.message("No plates detected. Try a closer or clearer image.")
            self.empty_text = "No plates detected"
            self.redraw()
            return
        self.rows.config(values=[f"Plate {i} of {len(plates)}" for i in range(1, len(plates)+1)])
        self.select_plate(0)
        self.message("Detection complete. Check the reading against the plate crop.")

    def select_plate(self, index):
        if not 0 <= index < len(self.plates):
            return
        self.rows.current(index)
        self.selected = index
        unreadable = self.plates[index]["plate_text"] == "UNREADABLE"
        self.copy.config(state="disabled" if unreadable else "normal")
        self.redraw()

    def draw_details(self):
        c = self.details
        c.delete("all")
        c.images = []
        w, h = c.winfo_width(), c.winfo_height()
        if min(w, h) < 2:
            return
        plate = self.plates[self.selected] if self.plates else None

        def text(x, y, value, size=13, color=INK, bold=False, anchor="nw"):
            c.create_text(x, y, text=value, anchor=anchor, fill=color,
                          font=("Helvetica Neue", size, "bold" if bold else "normal"))

        if plate:
            number = plate["plate_text"]
            text(0, 2, number, min(39, int(w / max(1, len(number)))), ACCENT, True)
            details = plate["character_details"]
            score = f"{plate['ocr_confidence']:.1%}" if details else "TrOCR"
            values = (f"{plate['confidence']:.1%}", score, plate["num_characters"])
        else:
            text(0, 10, self.empty_text if self.photo else "No image selected", 22, INK, True)
            details = []
            values = ("--", "--", "--")

        for i, (key, value) in enumerate(zip(("Detection", "OCR" if details else "Model", "Characters"), values)):
            x = i * w / 3
            text(x, 62, key, 12, MUTED)
            text(x, 81, value, 16, INK, True)
        c.create_line(0, 116, w, 116, fill=GROUND)
        text(0, 130, "PLATE CROP", 11, MUTED, True)
        crop_h = max(56, min(126, int(h * .24)))
        if plate:
            photo = thumbnail(plate["plate_image"], (min(w, 320), crop_h))
            c.images.append(photo)
            c.create_image(0, 155 + crop_h/2, image=photo, anchor="w")
        else:
            c.create_rectangle(0, 155, w, 155+crop_h, fill=CANVAS, outline="")
            text(w/2, 155+crop_h/2, "Plate preview", 13, MUTED, anchor="center")
        y = 170 + crop_h
        c.create_line(0, y, w, y, fill=GROUND)
        text(0, y+14, "CHARACTER BREAKDOWN", 11, MUTED, True)
        y += 40
        if not details:
            if plate:
                c.create_text(0, y, anchor="nw", width=w, fill=MUTED, font=("Helvetica Neue", 13),
                              text="TrOCR reads the complete plate. Select VGG19 and detect again for individual characters."
                              if plate["ocr_method"] == "TROCR" else "No individual characters found.")
            else:
                for i in range(7):
                    c.create_rectangle(i*w/7, y, (i+1)*w/7-5, y+min(104, h-y-3), fill=CANVAS, outline="")
            return

        step = min(64, w / len(details))
        height = min(140, h-y-2)
        for i, item in enumerate(details):
            x = i*step
            tile = step-4
            mid = x+tile/2
            confidence = item["confidence"]
            color = ACCENT if confidence >= .8 else "#995610"
            c.create_rectangle(x+1, y, x+tile, y+height, outline=GROUND)
            photo = thumbnail(item["image"], (max(1, int(tile)-8), max(1, height-58)))
            c.images.append(photo)
            c.create_image(mid, y+(height-50)/2, image=photo)
            text(mid, y+height-39, item["character"], 15, INK, True, "center")
            if tile >= 28:
                score = f"{confidence:.1%}" if tile >= 44 else f"{confidence:.0%}"
                text(mid, y+height-21, score, 10, color, False, "center")
            c.create_line(x+4, y+height-6, x+tile-3, y+height-6, fill=GROUND, width=3)
            c.create_line(x+4, y+height-6, x+4+(tile-7)*confidence, y+height-6, fill=color, width=3)

    def copy_plate(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.plates[self.selected]["plate_text"])
        self.message("Plate copied.")

    def resize(self, _):
        if self.resize_timer:
            self.root.after_cancel(self.resize_timer)
        self.resize_timer = self.root.after(80, self.redraw)

    def redraw(self):
        self.draw_details()
        canvas = self.preview
        canvas.delete("all")
        w, h = canvas.winfo_width(), canvas.winfo_height()
        if min(w, h) < 2:
            return
        if self.photo is None:
            canvas.create_text(w/2, h/2-14, text="Open a vehicle photo", fill=INK,
                               font=("Helvetica Neue", 22, "bold"))
            canvas.create_text(w/2, h/2+18, text="Choose Open images or Open folder above.",
                               fill=MUTED, font=("Helvetica Neue", 14))
            return
        fitted = ImageOps.contain(self.photo, (w, h), Image.Resampling.LANCZOS)
        canvas.image = ImageTk.PhotoImage(fitted)
        left, top = (w-fitted.width)//2, (h-fitted.height)//2
        canvas.create_image(left, top, anchor="nw", image=canvas.image)
        # Draw the selected box last so overlapping detections remain legible.
        for i in sorted(range(len(self.plates)), key=lambda n: n == self.selected):
            plate = self.plates[i]
            box = plate["bbox"]
            sx, sy = fitted.width/self.photo.width, fitted.height/self.photo.height
            x, y = left+box["x1"]*sx, top+box["y1"]*sy
            right, bottom = left+box["x2"]*sx, top+box["y2"]*sy
            active = i == self.selected
            color = MINT if active else "#eab450"
            tag = f"plate{i}"
            canvas.create_rectangle(x, y, right, bottom, outline=color, width=2, tags=tag)
            badge = max(0, y-21)
            title = f"{i+1}   {plate['plate_text']}   {plate['confidence']:.1%}" if active else str(i+1)
            caption = canvas.create_text(x+5, badge+10, text=title, anchor="w", tags=tag,
                                         fill=INK, font=("Helvetica Neue", 11, "bold"))
            edge = canvas.bbox(caption)[2]+5
            shift = min(0, w-edge)
            canvas.move(caption, shift, 0)
            bg = canvas.create_rectangle(x-1+shift, badge, edge+shift, badge+21,
                                         fill=color, outline="", tags=tag)
            canvas.tag_lower(bg, caption)
            canvas.tag_bind(tag, "<Button-1>", lambda _, n=i: self.select_plate(n))

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def thumbnail(uri, size):
    with Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))) as image:
        return ImageTk.PhotoImage(ImageOps.contain(image, size, Image.Resampling.LANCZOS))


if __name__ == "__main__":
    window = tk.Tk()
    app = PlateApp(window)
    window.mainloop()
