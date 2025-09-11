"""
paint_reworked.py

Reworked Paint Degradation Analyzer
- Robust model output interpretation (scalar/single-logit, softmax, TFLite)
- Toggle to invert model label mapping (Tools -> Invert model labels)
- Lighting compensation, calibration, batch + CSV, history, AR preview, PDF export
"""

import os
import math
import json
import csv
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, ttk, Frame, Label, messagebox, simpledialog, colorchooser

import numpy as np
import cv2
from PIL import Image, ImageTk
import matplotlib
matplotlib.use("Agg")  # avoid interactive backend issues
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Optional ML / report deps
TF_OK = True
try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing import image as keras_image
except Exception:
    TF_OK = False

REPORTLAB_OK = True
try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas as pdf_canvas
    from reportlab.lib.units import cm
except Exception:
    REPORTLAB_OK = False

SKIMAGE_OK = True
try:
    from skimage.metrics import structural_similarity as ssim
except Exception:
    SKIMAGE_OK = False

# -------------- Config / Defaults --------------
IMG_SIZE = (160, 160)   # model input size (adjust to your model)
MODEL_PATH = 'crack_classifier_model_v2.keras'   # optional
TFLITE_PATH = 'crack_classifier_model_v2.tflite' # optional
VALID_IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
HISTORY_DB = 'degradation_history.json'

# Heuristics defaults
DEFAULT_CEILING_HEIGHT_M = 2.8
DEFAULT_ASSUMED_DEPTH_M = 4.0
DEFAULT_DUST_PER_M2_G = 5.0
DEFAULT_PM25_FRACTION = 0.30
DEFAULT_PAINT_COVERAGE_M2_PER_L = 12.0
DEFAULT_LABOR_RATE_PER_M2 = 120.0
DEFAULT_PAINT_PRICE_PER_L = 350.0
DEFAULT_HQ_MULT = 1.6

# UI styling
BG_COLOR = "#f7f7fb"
FRAME_COLOR = "#ffffff"
FONT_TITLE = ("Helvetica", 16, "bold")
FONT_LABEL = ("Helvetica", 11)
FONT_BUTTON = ("Helvetica", 10, "bold")

# -------------- Utility --------------
def is_image_file(path):
    return os.path.splitext(path)[1].lower() in VALID_IMG_EXTENSIONS

def safe_float(x, default=0.0):
    try: return float(x)
    except Exception: return default

# -------------- Preprocessing helpers --------------
class Preprocessor:
    @staticmethod
    def compensate_lighting_bgr(img_bgr):
        """CLAHE on L-channel + gray-world white balance (safe if img_bgr is None)."""
        if img_bgr is None:
            return None
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l2 = clahe.apply(l)
        lab2 = cv2.merge([l2, a, b])
        img_eq = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
        # gray-world WB
        avg_b, avg_g, avg_r = [max(1.0, np.mean(img_eq[:,:,i])) for i in range(3)]
        k = (avg_r + avg_g + avg_b) / 3.0
        img_wb = img_eq.astype(np.float32)
        img_wb[:,:,0] *= (k / avg_b)
        img_wb[:,:,1] *= (k / avg_g)
        img_wb[:,:,2] *= (k / avg_r)
        return np.clip(img_wb, 0, 255).astype(np.uint8)

    @staticmethod
    def prepare_for_model(path, target_size=IMG_SIZE):
        """Load + resize using keras util (keeps RGB order as Keras expects)."""
        if not TF_OK:
            raise RuntimeError("TensorFlow/Keras not available")
        pil = keras_image.load_img(path, target_size=target_size)
        arr = keras_image.img_to_array(pil)
        arr = np.expand_dims(arr, axis=0)
        return arr

# -------------- Heuristic detectors --------------
class DetailDetectors:
    @staticmethod
    def detect_micro_cracks(img_bgr):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3,3), 0)
        edges = cv2.Canny(blur, 60, 140)
        kernel = np.ones((2,2), np.uint8)
        thin = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel, iterations=1)
        score = 100.0 * np.count_nonzero(thin) / thin.size
        return score, thin

    @staticmethod
    def detect_dampness(img_bgr):
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        dark = cv2.threshold(v, 80, 255, cv2.THRESH_BINARY_INV)[1]
        sat = cv2.threshold(s, 40, 255, cv2.THRESH_BINARY)[1]
        damp = cv2.bitwise_and(dark, sat)
        score = 100.0 * np.count_nonzero(damp) / damp.size
        return score, damp

    @staticmethod
    def stain_type(img_bgr):
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        mh, ms, mv = np.mean(h), np.mean(s), np.mean(v)
        if mv < 90 and ms > 60:
            return 'Mold/Mildew (likely)'
        if 5 < mh < 20 and ms > 80:
            return 'Rust/Red-stain (likely)'
        if ms < 35 and 90 < mv < 160:
            return 'Dust/Soiling (likely)'
        return 'General Fading/Peel (uncertain)'

    @staticmethod
    def surface_material(img_bgr):
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        var_lap = lap.var()
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.count_nonzero(edges) / edges.size
        if var_lap < 50 and edge_density < 0.03:
            return 'Plaster/Cement (smooth)'
        if var_lap > 200 and edge_density > 0.08:
            return 'Wood/Panel (textured grain)'
        return 'Drywall/Unknown'

# -------------- Predictor --------------
class Predictor:
    @staticmethod
    def fit_linear_months(xs, ys):
        if len(xs) < 2:
            return 0.0, ys[-1] if ys else 0.0
        x = np.array(xs, dtype=float)
        y = np.array(ys, dtype=float)
        A = np.vstack([x, np.ones(len(x))]).T
        slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
        return slope, intercept

    @staticmethod
    def months_until_threshold(xs, ys, threshold=60.0):
        slope, intercept = Predictor.fit_linear_months(xs, ys)
        if slope <= 1e-6:
            return None
        x_thr = (threshold - intercept) / slope
        latest = xs[-1] if xs else 0.0
        remaining = x_thr - latest
        return max(0.0, remaining)

# -------------- Main App --------------
class PaintAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Paint Analyzer (Reworked)")
        self.root.geometry("1350x900")
        self.root.minsize(1000, 700)
        self.root.configure(bg=BG_COLOR)

        # Model state
        self.model = None
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        # If True, index 1 of a 2-element softmax is considered 'Degraded'. Toggleable.
        self.model_index_1_is_degraded = True

        # images / results
        self.original_pil_image = None
        self.last_img_bgr = None
        self.last_results = None
        self.batch_results = []

        # calibration & settings
        self.px_per_meter = None
        self.ceiling_height_m = DEFAULT_CEILING_HEIGHT_M
        self.assumed_depth_m = DEFAULT_ASSUMED_DEPTH_M
        self.dust_per_m2_g = DEFAULT_DUST_PER_M2_G
        self.pm25_fraction = DEFAULT_PM25_FRACTION
        self.paint_coverage_m2_per_l = DEFAULT_PAINT_COVERAGE_M2_PER_L
        self.labor_rate_per_m2 = DEFAULT_LABOR_RATE_PER_M2
        self.paint_price_per_l = DEFAULT_PAINT_PRICE_PER_L
        self.hq_multiplier = DEFAULT_HQ_MULT

        self.current_wall_id = "default_wall"
        self.history = {}

        self.selected_repaint_color = (200,200,200)

        self.setup_styles()
        self.load_models()
        self.build_ui()
        self.load_history()

    # ---------------- UI / Styles ----------------
    def setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TNotebook', background=BG_COLOR, borderwidth=0)
        style.configure('TNotebook.Tab', background=BG_COLOR, padding=[10,5], font=FONT_BUTTON)
        style.map('TNotebook.Tab', background=[('selected', FRAME_COLOR)])
        style.configure('App.TFrame', background=FRAME_COLOR)
        style.configure('TButton', font=FONT_BUTTON, padding=8)
        style.configure('TProgressbar', thickness=18, troughcolor=BG_COLOR, background='#0078d4')
        style.configure('Treeview', rowheight=25, font=FONT_LABEL)

    def build_ui(self):
        menubar = tk.Menu(self.root)
        tools = tk.Menu(menubar, tearoff=0)
        tools.add_command(label="Settings (room/pm2.5/paint)", command=self.open_settings_dialog)
        tools.add_command(label="Calibration (ref object)", command=self.calibrate_popup)
        tools.add_separator()
        tools.add_command(label="Toggle model label mapping (Invert)", command=self.toggle_model_mapping)
        tools.add_command(label="About / Assumptions", command=self.show_assumptions)
        menubar.add_cascade(label="Tools", menu=tools)
        self.root.config(menu=menubar)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(expand=True, fill='both', padx=10, pady=10)

        self.tab_single = ttk.Frame(self.notebook, style='App.TFrame')
        self.tab_batch = ttk.Frame(self.notebook, style='App.TFrame')
        self.tab_history = ttk.Frame(self.notebook, style='App.TFrame')
        self.tab_ar = ttk.Frame(self.notebook, style='App.TFrame')
        self.tab_report = ttk.Frame(self.notebook, style='App.TFrame')

        self.notebook.add(self.tab_single, text='Single Image Analyzer')
        self.notebook.add(self.tab_batch, text='Batch Processor')
        self.notebook.add(self.tab_history, text='History & Prediction')
        self.notebook.add(self.tab_ar, text='AR Repaint Preview')
        self.notebook.add(self.tab_report, text='Reports & Export')

        self.create_single_tab()
        self.create_batch_tab()
        self.create_history_tab()
        self.create_ar_tab()
        self.create_report_tab()

    # ---------------- Model loading (robust) ----------------
    def load_models(self):
        # If TensorFlow unavailable, skip model loading
        if not TF_OK:
            print("[INFO] TensorFlow not available; running in heuristic-only mode.")
            return
        # Try TFLite first
        if os.path.exists(TFLITE_PATH):
            try:
                self.interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
                print("[INFO] Loaded TFLite model:", TFLITE_PATH)
                return
            except Exception as e:
                print("[WARN] Failed to load TFLite:", e)
                self.interpreter = None
        # Try Keras model
        if os.path.exists(MODEL_PATH):
            try:
                self.model = tf.keras.models.load_model(MODEL_PATH)
                print("[INFO] Loaded Keras model:", MODEL_PATH)
            except Exception as e:
                print("[WARN] Failed to load Keras model:", e)
                self.model = None
        else:
            print("[INFO] No model file found; using heuristics.")

    def toggle_model_mapping(self):
        # Invert the mapping for 2-class softmax outputs
        self.model_index_1_is_degraded = not self.model_index_1_is_degraded
        messagebox.showinfo("Mapping toggled", f"model_index_1_is_degraded = {self.model_index_1_is_degraded}")

    # ---------------- Menus / Settings ----------------
    def open_settings_dialog(self):
        try:
            ch = simpledialog.askfloat("Ceiling height (m)", "Enter ceiling height in meters:", initialvalue=self.ceiling_height_m)
            if ch is not None: self.ceiling_height_m = float(ch)
            ad = simpledialog.askfloat("Assumed room depth (m)", "Enter assumed room depth (m):", initialvalue=self.assumed_depth_m)
            if ad is not None: self.assumed_depth_m = float(ad)
            dpm = simpledialog.askfloat("Dust per m² (g)", "Est dust per m² (g):", initialvalue=self.dust_per_m2_g)
            if dpm is not None: self.dust_per_m2_g = float(dpm)
            pm25f = simpledialog.askfloat("PM2.5 fraction", "Fraction of dust mass that is PM2.5 (0-1):", initialvalue=self.pm25_fraction)
            if pm25f is not None: self.pm25_fraction = float(pm25f)
            messagebox.showinfo("Settings", "Saved.")
        except Exception as e:
            messagebox.showerror("Settings error", str(e))

    def show_assumptions(self):
        txt = (
            "Assumptions & notes:\n\n"
            "- Model input preprocessing must match training (image size, scaling).\n"
            "- If your model uses a 2-element softmax, by default index 1 => 'Degraded'.\n"
            "  Use Tools -> Toggle model label mapping to invert if your model uses a different order.\n"
            "- PM2.5 and cost estimates are heuristic approximations."
        )
        messagebox.showinfo("Assumptions", txt)

    # ---------------- Calibration ----------------
    def calibrate_popup(self):
        img_path = filedialog.askopenfilename(title="Select calibration image (photo with known-width object)",
                                              filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp *.bmp")])
        if not img_path:
            return
        real_cm = simpledialog.askfloat("Reference width (cm)", "Enter object width in cm (e.g., A4 = 21.0):", initialvalue=21.0)
        if real_cm is None or real_cm <= 0:
            messagebox.showwarning("Calibration", "Invalid width.")
            return
        img = cv2.imread(img_path)
        if img is None:
            messagebox.showerror("Calibration", "Unable to read image.")
            return
        clone = img.copy()
        pts = []
        def click_event(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                pts.append((x,y))
                cv2.circle(clone, (x,y), 4, (0,255,0), -1)
                if len(pts) >= 2:
                    cv2.line(clone, pts[-2], pts[-1], (0,255,0), 2)
                cv2.imshow("Calibration - click two points (ESC to finish)", clone)
        cv2.imshow("Calibration - click two points (ESC to finish)", clone)
        cv2.setMouseCallback("Calibration - click two points (ESC to finish)", click_event)
        while True:
            k = cv2.waitKey(1) & 0xFF
            if k == 27 or len(pts) >= 2:
                break
        cv2.destroyAllWindows()
        if len(pts) < 2:
            messagebox.showinfo("Calibration", "No points selected.")
            return
        (x1,y1), (x2,y2) = pts[0], pts[1]
        pixel_dist = math.hypot(x2-x1, y2-y1)
        meters = real_cm / 100.0
        self.px_per_meter = pixel_dist / meters if meters>0 else None
        if self.px_per_meter and self.px_per_meter>0:
            messagebox.showinfo("Calibration", f"Saved: {self.px_per_meter:.2f} px/m")
        else:
            messagebox.showwarning("Calibration", "Failed to compute scale.")

    # ---------------- Build Tabs ----------------
    def create_single_tab(self):
        t = self.tab_single
        t.rowconfigure(0, weight=1)
        t.columnconfigure(0, weight=3)
        t.columnconfigure(1, weight=2)

        self.left_frame = Frame(t, bg='black', bd=2, relief=tk.SUNKEN)
        self.left_frame.grid(row=0, column=0, sticky='nsew', padx=(10,5), pady=10)
        self.image_label = Label(self.left_frame, text="Select an image to analyze", font=FONT_TITLE, bg='black', fg='white')
        self.image_label.pack(expand=True, fill='both')
        self.left_frame.bind('<Configure>', self.on_image_frame_resize)

        right = Frame(t, bg=FRAME_COLOR)
        right.grid(row=0, column=1, sticky='nsew', padx=(5,10), pady=10)
        right.rowconfigure(2, weight=1)
        right.columnconfigure(0, weight=1)

        controls = ttk.LabelFrame(right, text="Controls")
        controls.grid(row=0, column=0, sticky='ew', pady=(0,10))
        ttk.Button(controls, text="Select Image", command=self.run_single_image).grid(row=0, column=0, sticky='ew', padx=10, pady=8)
        self.condition_label = Label(controls, text="Condition: -", font=FONT_TITLE, bg=FRAME_COLOR)
        self.condition_label.grid(row=1, column=0, pady=(4,4))
        self.confidence_label = Label(controls, text="Confidence: -", font=FONT_LABEL, bg=FRAME_COLOR)
        self.confidence_label.grid(row=2, column=0, pady=(0,8))

        analysis = ttk.LabelFrame(right, text="Detailed Analysis")
        analysis.grid(row=1, column=0, sticky='nsew')
        analysis.columnconfigure(0, weight=1)
        analysis.rowconfigure(4, weight=1)

        metrics = Frame(analysis, bg=FRAME_COLOR)
        metrics.grid(row=0, column=0, sticky='ew', padx=10, pady=10)
        self.area_label = Label(metrics, text="Est. Degraded Area: -", font=FONT_LABEL, bg=FRAME_COLOR, anchor='w'); self.area_label.pack(fill='x')
        self.zones_label = Label(metrics, text="Degradation Zones: -", font=FONT_LABEL, bg=FRAME_COLOR, anchor='w'); self.zones_label.pack(fill='x')
        self.room_area_label = Label(metrics, text="Estimated Room Area (m²): -", font=FONT_LABEL, bg=FRAME_COLOR, anchor='w'); self.room_area_label.pack(fill='x')
        self.pm25_label = Label(metrics, text="Estimated PM2.5 Increase (µg/m³): -", font=FONT_LABEL, bg=FRAME_COLOR, anchor='w'); self.pm25_label.pack(fill='x')
        self.surface_label = Label(metrics, text="Surface Material: -", font=FONT_LABEL, bg=FRAME_COLOR, anchor='w'); self.surface_label.pack(fill='x')
        self.stain_label = Label(metrics, text="Stain Type: -", font=FONT_LABEL, bg=FRAME_COLOR, anchor='w'); self.stain_label.pack(fill='x')

        Label(analysis, text="Severity & Action", font=("Helvetica", 12, "bold"), bg=FRAME_COLOR).grid(row=1, column=0, pady=(6,0))
        self.severity_label = Label(analysis, text="-", font=FONT_LABEL, bg=FRAME_COLOR); self.severity_label.grid(row=2, column=0, pady=(0,10))

        graphs_frame = Frame(analysis, bg=FRAME_COLOR)
        graphs_frame.grid(row=4, column=0, sticky='nsew', padx=5, pady=5)
        self.fig, (self.ax_sev, self.ax_aqi) = plt.subplots(1,2, figsize=(6,2.8), dpi=90)
        self.fig.set_facecolor(FRAME_COLOR); self.fig.tight_layout(pad=3.0)
        self.canvas = FigureCanvasTkAgg(self.fig, master=graphs_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

    def create_batch_tab(self):
        p = ttk.PanedWindow(self.tab_batch, orient=tk.VERTICAL)
        p.pack(fill='both', expand=True, padx=10, pady=10)

        top = ttk.Frame(p)
        p.add(top, weight=2)
        top.rowconfigure(2, weight=1)
        top.columnconfigure(0, weight=1)

        ctrl = Frame(top, bg=FRAME_COLOR)
        ctrl.grid(row=0, column=0, sticky='ew', pady=(0,6))
        ttk.Button(ctrl, text="Select Folder to Analyze", command=self.run_batch_processing).pack(side=tk.LEFT, padx=6, pady=6)
        self.export_button = ttk.Button(ctrl, text="Export Results to CSV", command=self.export_to_csv, state=tk.DISABLED)
        self.export_button.pack(side=tk.LEFT, padx=6, pady=6)

        prog = Frame(top, bg=FRAME_COLOR); prog.grid(row=1, column=0, sticky='ew', pady=6, padx=6)
        prog.columnconfigure(0, weight=1)
        self.batch_progress = ttk.Progressbar(prog); self.batch_progress.grid(row=0, column=0, sticky='ew')
        self.batch_status_label = Label(prog, text="Status: Idle", anchor='w', bg=FRAME_COLOR, font=FONT_LABEL); self.batch_status_label.grid(row=0,column=1,padx=8)

        results_frame = Frame(top); results_frame.grid(row=2, column=0, sticky='nsew')
        results_frame.rowconfigure(0, weight=1); results_frame.columnconfigure(0, weight=1)
        cols = ('Filename','Condition','Confidence','Degraded Area (%)','Severity','Room Area (m2)','Est. PM2.5 (µg/m3)')
        self.tree = ttk.Treeview(results_frame, columns=cols, show='headings')
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=160, anchor='center')
        self.tree.column('Filename', stretch=True)
        self.tree.grid(row=0, column=0, sticky='nsew')
        sb = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=self.tree.yview); sb.grid(row=0, column=1, sticky='ns')
        self.tree.configure(yscroll=sb.set)

        dash = ttk.LabelFrame(p, text="Batch Dashboard"); p.add(dash, weight=3)
        self.dashboard_fig = plt.figure(figsize=(12,6), dpi=80, facecolor=FRAME_COLOR)
        self.dashboard_canvas = FigureCanvasTkAgg(self.dashboard_fig, master=dash)
        self.dashboard_canvas.get_tk_widget().pack(fill='both', expand=True, padx=6, pady=6)

    def create_history_tab(self):
        frame = ttk.Frame(self.tab_history, padding=10); frame.pack(fill='both', expand=True)
        top = ttk.Frame(frame); top.pack(fill='x', pady=5)
        ttk.Label(top, text="Wall ID:").pack(side='left')
        self.wall_id_var = tk.StringVar(value=self.current_wall_id)
        ttk.Entry(top, textvariable=self.wall_id_var, width=25).pack(side='left', padx=6)
        ttk.Button(top, text="Switch", command=self.apply_wall_id_from_field).pack(side='left', padx=6)
        ttk.Button(top, text="Add Current Result to History", command=self.add_current_to_history).pack(side='left', padx=6)

        self.hist_fig = plt.figure(figsize=(8,3), dpi=100, facecolor=FRAME_COLOR)
        self.hist_ax = self.hist_fig.add_subplot(111)
        self.hist_canvas = FigureCanvasTkAgg(self.hist_fig, master=frame)
        self.hist_canvas.get_tk_widget().pack(fill='both', expand=True)

        self.pred_label = ttk.Label(frame, text="Prediction: -"); self.pred_label.pack(anchor='w', pady=6)
        ttk.Button(frame, text="Recompute Prediction", command=self.update_history_plot).pack(anchor='w')

    def create_ar_tab(self):
        frame = ttk.Frame(self.tab_ar, padding=10); frame.pack(fill='both', expand=True)
        ttk.Button(frame, text="Pick Repaint Color", command=self.pick_color).pack(anchor='w')
        self.ar_canvas = tk.Canvas(frame, bg='black', height=500); self.ar_canvas.pack(fill='both', expand=True, pady=8)
        ttk.Button(frame, text="Render AR Preview from Loaded Image", command=self.render_ar_preview).pack(anchor='w', pady=4)

    def create_report_tab(self):
        frame = ttk.Frame(self.tab_report, padding=10); frame.pack(fill='both', expand=True)
        ttk.Button(frame, text="Generate PDF of Last Analysis", command=self.generate_pdf_report).pack(anchor='w', pady=4)
        ttk.Label(frame, text="PDF uses reportlab (optional).").pack(anchor='w')

    # ---------------- History storage ----------------
    def load_history(self):
        self.history = {}
        if os.path.exists(HISTORY_DB):
            try:
                with open(HISTORY_DB, 'r') as f: self.history = json.load(f)
            except Exception:
                self.history = {}

    def save_history(self):
        try:
            with open(HISTORY_DB, 'w') as f: json.dump(self.history, f, indent=2)
        except Exception as e:
            messagebox.showwarning("History", f"Failed to save history: {e}")

    def apply_wall_id_from_field(self):
        wall = self.wall_id_var.get().strip()
        if wall:
            self.current_wall_id = wall
            messagebox.showinfo("Wall", f"Tracking: {self.current_wall_id}")
            self.update_history_plot()

    def add_current_to_history(self):
        if not self.last_results:
            messagebox.showinfo("History", "Analyze an image first.")
            return
        wall = self.current_wall_id
        r = self.last_results
        entry = {'ts': datetime.now().isoformat(timespec='seconds'),
                 'area_perc': float(r.get('area_perc', 0.0)),
                 'severity': float(r.get('severity_score', 0.0)),
                 'pm25': float(r.get('est_pm25_ug_m3', 0.0))}
        self.history.setdefault(wall, []).append(entry)
        self.save_history()
        self.update_history_plot()

    def update_history_plot(self):
        wall = self.current_wall_id
        data = self.history.get(wall, [])
        self.hist_ax.clear()
        self.hist_ax.set_facecolor(FRAME_COLOR)
        if not data:
            self.hist_ax.text(0.5,0.5,'No history for this wall. Add results.', ha='center', va='center')
            self.hist_canvas.draw(); self.pred_label.config(text="Prediction: -"); return
        dates = [datetime.fromisoformat(d['ts']) for d in data]
        months = [(d - dates[0]).days/30.0 for d in dates]
        severities = [safe_float(d['severity']) for d in data]
        self.hist_ax.plot(months, severities, marker='o'); self.hist_ax.set_xlabel('Months'); self.hist_ax.set_ylabel('Severity')
        self.hist_ax.set_title(f'Degradation over time — {wall}')
        self.hist_canvas.draw()
        eta = Predictor.months_until_threshold(months, severities, threshold=60.0)
        if eta is None:
            self.pred_label.config(text="Prediction: Not enough data or non-increasing trend.")
        else:
            self.pred_label.config(text=f"Prediction: ~{eta:.1f} months until repaint recommended (severity ≥ 60).")

    # ---------------- AR ----------------
    def pick_color(self):
        color = colorchooser.askcolor(title="Choose repaint color")
        if color and color[0] is not None:
            r,g,b = color[0]; self.selected_repaint_color = (int(b),int(g),int(r))

    def render_ar_preview(self):
        if self.last_img_bgr is None:
            messagebox.showinfo("AR", "Load and analyze an image first.")
            return
        img = self.last_img_bgr.copy()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 140)
        edges = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=1)
        inv = cv2.bitwise_not(edges)
        mask = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, np.ones((15,15), np.uint8), iterations=2)
        mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]
        mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        color_layer = np.full_like(img, self.selected_repaint_color)
        ar = np.where(mask3>200, cv2.addWeighted(img,0.5,color_layer,0.5,0), img)
        self.display_on_canvas(self.ar_canvas, ar)

    def display_on_canvas(self, canvas_widget, bgr_img):
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        w = max(400, canvas_widget.winfo_width())
        h = max(300, canvas_widget.winfo_height())
        pil.thumbnail((w-10,h-10), Image.Resampling.LANCZOS)
        tkimg = ImageTk.PhotoImage(pil)
        canvas_widget.delete('all')
        canvas_widget.create_image((w//2, h//2), image=tkimg)
        canvas_widget.image = tkimg

    # ---------------- Reports ----------------
    def generate_pdf_report(self):
        if not REPORTLAB_OK:
            messagebox.showwarning("PDF", "reportlab not installed. pip install reportlab")
            return
        if not self.last_results:
            messagebox.showinfo("PDF", "Analyze an image first.")
            return
        savepath = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=[("PDF","*.pdf")])
        if not savepath: return
        r = self.last_results
        c = pdf_canvas.Canvas(savepath, pagesize=A4); W,H = A4
        c.setFont("Helvetica-Bold", 16); c.drawString(2*cm, H-2*cm, "Paint Degradation Report")
        c.setFont("Helvetica", 10)
        lines = [
            f"File: {os.path.basename(r.get('filepath',''))}",
            f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            f"Condition: {r.get('label','-')} ({r.get('confidence','-') if r.get('confidence') is not None else 'heuristic'})",
            f"Severity: {r.get('severity_text','-')} (score {r.get('severity_score',0):.1f})",
            f"Degraded Area: {r.get('area_perc',0):.3f}% | Zones: {r.get('zones',0)}",
            f"Room area: {r.get('room_area_m2',0):.2f} m² | Volume: {r.get('room_volume_m3',0):.1f} m³",
            f"Est. PM2.5: {r.get('est_pm25_ug_m3',0):.1f} µg/m³",
            f"Surface: {r.get('surface','-')} | Stain: {r.get('stain','-')}",
        ]
        y = H-3*cm
        for ln in lines:
            c.drawString(2*cm, y, ln); y -= 0.6*cm
        c.showPage(); c.save()
        messagebox.showinfo("PDF", f"Saved report to {savepath}")

    # ---------------- Single image flow ----------------
    def run_single_image(self):
        path = filedialog.askopenfilename(title="Select an Image File", filetypes=[("Image Files", "*.jpg *.jpeg *.png *.webp *.bmp")])
        if not path: return
        pil = Image.open(path)
        if pil.mode == 'RGBA': pil = pil.convert('RGB')
        self.original_pil_image = pil
        bgr = cv2.imread(path)
        if bgr is None:
            messagebox.showerror("Image", "Failed to read image.")
            return
        self.last_img_bgr = Preprocessor.compensate_lighting_bgr(bgr)
        results = self.process_single_image(path)
        self.last_results = results
        self.update_single_image_ui(results)
        self.display_image(results)

    def update_single_image_ui(self, results):
        self.condition_label.config(text=f"Condition: {results['label']}", fg=results['color'])
        conf = results.get('confidence')
        self.confidence_label.config(text=f"Confidence: {conf:.2f}%" if conf is not None else "Confidence: (heuristic)")
        for ax in (self.ax_sev, self.ax_aqi):
            ax.clear(); ax.set_facecolor(FRAME_COLOR)
        if results['label'] == "Degraded":
            self.area_label.config(text=f"Est. Degraded Area: {results['area_perc']:.3f}%")
            self.zones_label.config(text=f"Degradation Zones: {results['zones']}")
            self.room_area_label.config(text=f"Estimated Room Area (m²): {results['room_area_m2']:.2f}")
            self.pm25_label.config(text=f"Estimated PM2.5 Increase (µg/m³): {results['est_pm25_ug_m3']:.1f}")
            self.surface_label.config(text=f"Surface Material: {results.get('surface','-')}")
            self.stain_label.config(text=f"Stain Type: {results.get('stain','-')}")
            self.severity_label.config(text=results['severity_text'], fg=results['severity_color'])
            self.ax_sev.barh(['Severity'], [results['severity_score']], color=results['severity_color']); self.ax_sev.set_xlim(0,100)
            aqi_base = 50
            aqi_est = aqi_base + (results['est_pm25_ug_m3'] / 12.0) * 25.0
            self.ax_aqi.bar(['Baseline','Estimated'], [aqi_base, aqi_est], edgecolor='black')
            for i,v in enumerate([aqi_base, aqi_est]): self.ax_aqi.text(i, v+2, f"{v:.1f}", ha='center')
        else:
            for lbl in (self.area_label, self.zones_label, self.room_area_label, self.pm25_label, self.surface_label, self.stain_label):
                key = lbl.cget('text').split(':')[0]; lbl.config(text=f"{key}: N/A")
            self.severity_label.config(text="No Action Needed", fg='green')
            for ax in (self.ax_sev, self.ax_aqi): ax.text(0.5,0.5,'N/A', ha='center', va='center', transform=ax.transAxes)
        self.canvas.draw()

    def display_image(self, results=None):
        pil = self.original_pil_image
        if results and results.get('label') == 'Degraded' and results.get('highlighted_img') is not None:
            pil = Image.fromarray(cv2.cvtColor(results['highlighted_img'], cv2.COLOR_BGR2RGB))
        if pil is None:
            return
        fw, fh = self.left_frame.winfo_width(), self.left_frame.winfo_height()
        if fw <= 1 or fh <= 1: return
        img_copy = pil.copy(); img_copy.thumbnail((fw-10, fh-10), Image.Resampling.LANCZOS)
        tkimg = ImageTk.PhotoImage(img_copy)
        self.image_label.config(image=tkimg, text=""); self.image_label.image = tkimg

    def on_image_frame_resize(self, event):
        self.display_image(self.last_results)

    # ---------------- Batch ----------------
    def run_batch_processing(self):
        folder = filedialog.askdirectory(title="Select Folder with Images")
        if not folder: return
        use_cal = False
        if self.px_per_meter is not None:
            use_cal = messagebox.askyesno("Calibration", "Use calibration for size estimation?")
        else:
            if not messagebox.askokcancel("No calibration", "No calibration set; estimates will be heuristic. Continue?"):
                return
        # quick overrides
        try:
            ch = simpledialog.askfloat("Ceiling height (m)", "Enter ceiling height:", initialvalue=self.ceiling_height_m)
            if ch is not None: self.ceiling_height_m = float(ch)
        except Exception:
            pass
        # reset UI
        for i in self.tree.get_children(): self.tree.delete(i)
        self.batch_results.clear()
        files = [f for f in os.listdir(folder) if is_image_file(os.path.join(folder,f))]
        total = len(files)
        if total == 0: messagebox.showinfo("No Images", "Selected folder contains no valid images."); return
        self.batch_progress['maximum'] = total
        for i, fname in enumerate(files):
            path = os.path.join(folder, fname)
            res = self.process_single_image(path, use_calibration=use_cal)
            row = (os.path.basename(res['filepath']), res['label'], f"{res['confidence']:.2f}%" if res.get('confidence') else "heuristic",
                   f"{res.get('area_perc',0):.3f}", res.get('severity_text','N/A'), f"{res.get('room_area_m2',0):.2f}", f"{res.get('est_pm25_ug_m3',0):.1f}")
            self.tree.insert("", "end", values=row)
            self.batch_results.append(res)
            self.batch_progress['value'] = i+1
            self.batch_status_label.config(text=f"Processing {i+1}/{total}...")
            self.root.update_idletasks()
        self.batch_status_label.config(text=f"Done. Processed {total} images.")
        self.export_button.config(state=tk.NORMAL)
        self.update_batch_dashboard()

    def export_to_csv(self):
        if not self.batch_results:
            messagebox.showerror("Export", "No results to export.")
            return
        save = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV","*.csv")])
        if not save: return
        headers = ['filename','condition','confidence_pct','degraded_area_pct','degradation_zones','severity_score','severity_action','room_area_m2','est_pm25_ug_m3','surface','stain']
        try:
            with open(save, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f); w.writerow(headers)
                for r in self.batch_results:
                    w.writerow([os.path.basename(r.get('filepath','')), r.get('label',''), r.get('confidence') if r.get('confidence') else 'heuristic',
                                f"{r.get('area_perc',0):.3f}", r.get('zones',0), f"{r.get('severity_score',0):.1f}", r.get('severity_text','N/A'),
                                f"{r.get('room_area_m2',0):.2f}", f"{r.get('est_pm25_ug_m3',0):.1f}", r.get('surface','-'), r.get('stain','-')])
            messagebox.showinfo("Export", f"Saved CSV to {save}")
        except Exception as e:
            messagebox.showerror("Export", f"Failed to export: {e}")

    def update_batch_dashboard(self):
        fig = self.dashboard_fig; fig.clear()
        if not self.batch_results:
            fig.text(0.5,0.5,'No data.\nRun batch analysis to populate dashboard.', ha='center'); self.dashboard_canvas.draw(); return
        degraded = [r for r in self.batch_results if r.get('label')=='Degraded']
        fig.subplots_adjust(wspace=0.35, hspace=0.6, top=0.92, bottom=0.08)
        ax1 = fig.add_subplot(2,3,1); ax1.set_facecolor(FRAME_COLOR)
        ax1.pie([len(degraded), len(self.batch_results)-len(degraded)], labels=['Degraded','Good'], autopct='%1.1f%%', startangle=90)
        ax1.set_title('Overall Condition')
        ax2 = fig.add_subplot(2,3,2); ax2.set_facecolor(FRAME_COLOR)
        if degraded:
            sev_texts = [r.get('severity_text','N/A') for r in degraded]
            counts = {'Minor': sev_texts.count('Minor Touch-up'), 'Medium': sev_texts.count('Repainting Recommended'), 'Major': sev_texts.count('Major Restoration')}
            ax2.bar(list(counts.keys()), list(counts.values())); ax2.set_title('Severity counts')
        else:
            ax2.text(0.5,0.5,'No degraded images', ha='center')
        ax3 = fig.add_subplot(2,3,3); ax3.set_facecolor(FRAME_COLOR)
        if degraded:
            areas = [r.get('area_perc',0) for r in degraded]; ax3.hist(areas, bins=8); ax3.set_title('Area % distribution')
        else:
            ax3.text(0.5,0.5,'No degraded images', ha='center')
        ax4 = fig.add_subplot(2,3,4); ax4.set_facecolor(FRAME_COLOR)
        if degraded:
            pa = [r.get('room_area_m2',0) for r in degraded]; pp = [r.get('est_pm25_ug_m3',0) for r in degraded]; ax4.scatter(pa, pp); ax4.set_title('Room area vs PM2.5')
        else:
            ax4.text(0.5,0.5,'No degraded images', ha='center')
        ax5 = fig.add_subplot(2,3,5); ax5.set_facecolor(FRAME_COLOR)
        if degraded:
            pm = [r.get('est_pm25_ug_m3',0) for r in degraded]; ax5.boxplot(pm, vert=False); ax5.set_title('PM2.5 distribution')
        else:
            ax5.text(0.5,0.5,'No degraded images', ha='center')
        ax6 = fig.add_subplot(2,3,6); ax6.set_facecolor(FRAME_COLOR)
        if degraded:
            pm = [r.get('est_pm25_ug_m3',0) for r in degraded]; ax6.bar(range(len(pm)), pm); ax6.set_title('PM2.5 per image')
        else:
            ax6.text(0.5,0.5,'No degraded images', ha='center')
        self.dashboard_canvas.draw()

    # ---------------- Core processing (robust model handling) ----------------
    def process_single_image(self, filepath, use_calibration=False):
        """
        Returns a results dict with keys:
         filepath, label ('Degraded'|'Good'), confidence (0-100 float or None), color,
         area_perc, zones, highlighted_img, room_area_m2, room_volume_m3,
         est_pm25_ug_m3, severity_score, severity_text, severity_color, aqi_impact, surface, stain
        """
        results = {'filepath': filepath}

        # Try model inference if available (handle scalar/logit or 2-class softmax)
        score = None
        label = 'Good'; color='green'; confidence=None
        if TF_OK and (self.interpreter is not None or self.model is not None):
            try:
                if self.interpreter is not None:
                    # TFLite path
                    arr = keras_image.load_img(filepath, target_size=IMG_SIZE) if TF_OK else None
                    if arr is not None:
                        arr = keras_image.img_to_array(arr); arr = np.expand_dims(arr,0).astype(np.float32)
                    else:
                        # fallback: read with cv2 and resize + convert BGR->RGB
                        img = cv2.imread(filepath)
                        img = cv2.resize(img, IMG_SIZE); img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        arr = np.expand_dims(img.astype(np.float32), 0)
                    self.interpreter.set_tensor(self.input_details[0]['index'], arr)
                    self.interpreter.invoke()
                    out = self.interpreter.get_tensor(self.output_details[0]['index'])
                    out = np.array(out).reshape(-1)
                else:
                    arr = Preprocessor.prepare_for_model(filepath, IMG_SIZE)
                    pred = self.model.predict(arr, verbose=0)
                    out = np.array(pred).reshape(-1)
                # interpret out
                if out.size == 1:
                    # scalar/logit/probability -> treat >0.5 as degraded
                    sc = float(out[0])
                    # If model used logit (no sigmoid) values large magnitude possible; map via sigmoid if outside [0,1]
                    if sc < 0.0 or sc > 1.0:
                        # assume logit -> sigmoid
                        prob = 1.0 / (1.0 + math.exp(-sc))
                    else:
                        prob = sc
                    score = prob
                    if prob > 0.5:
                        label = 'Degraded'; color='red'; confidence = prob*100.0
                    else:
                        label = 'Good'; color='green'; confidence = (1.0-prob)*100.0
                elif out.size == 2:
                    # two-class softmax (or two logits). Pick argmax and map to label.
                    idx = int(np.argmax(out))
                    # By default we assume index 1 => Degraded. Allow toggle via setting.
                    if self.model_index_1_is_degraded:
                        label = 'Degraded' if idx == 1 else 'Good'
                    else:
                        label = 'Degraded' if idx == 0 else 'Good'
                    # confidence as softmax probability for chosen class (if out in [0,1])
                    if (out >= 0.0).all() and (out <= 1.0).all():
                        conf = float(out[idx])
                    else:
                        # apply softmax
                        ex = np.exp(out - np.max(out)); soft = ex / ex.sum()
                        conf = float(soft[idx])
                    confidence = conf*100.0
                else:
                    # multi-class >2: consider 'Degraded' if any non-zero defect class exists.
                    # We'll treat argmax != index_of_good (assume index 0 is good) as degraded
                    idx = int(np.argmax(out))
                    if idx == 0:
                        label = 'Good'; color='green'
                    else:
                        label = 'Degraded'; color='red'
                    # set confidence roughly
                    if (out >= 0.0).all() and (out <= 1.0).all():
                        confidence = float(np.max(out))*100.0
                    else:
                        ex = np.exp(out - np.max(out)); soft = ex/ ex.sum(); confidence = float(np.max(soft))*100.0
            except Exception as e:
                print("[WARN] Model inference failed:", e)
                score = None
                label = 'Good'; color='green'; confidence=None
        else:
            # No model: simple heuristic (edge density)
            img = cv2.imread(filepath)
            if img is not None:
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                edges = cv2.Canny(gray, 60, 140)
                edge_pct = 100.0 * np.count_nonzero(edges) / edges.size
                if edge_pct > 1.2:
                    label = 'Degraded'; color='red'; confidence=None
                else:
                    label = 'Good'; color='green'; confidence=None

        results.update({'label': label, 'confidence': confidence, 'color': color})

        # --- Detailed analysis (compute area, zones, room, PM2.5, severity) ---
        img = cv2.imread(filepath)
        if img is None:
            # fill default fields
            results.update({'area_perc':0.0,'zones':0,'highlighted_img':None,'room_area_m2':0.0,'room_volume_m3':0.0,
                            'est_pm25_ug_m3':0.0,'severity_score':0.0,'aqi_impact':0.0,'severity_text':'N/A','severity_color':'green',
                            'surface':'-','stain':'-'})
            return results

        img = Preprocessor.compensate_lighting_bgr(img)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5,5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        area_perc = (np.count_nonzero(edges) / (edges.shape[0]*edges.shape[1])) * 100.0
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        zones = len(contours)
        mask = np.zeros_like(img)
        mask[edges != 0] = [0,0,255]
        highlighted = cv2.addWeighted(img, 0.8, mask, 1, 0)

        surface = DetailDetectors.surface_material(img)
        stain = DetailDetectors.stain_type(img)

        # room estimate
        h,w = img.shape[:2]
        if use_calibration := False:  # placeholder: batch passes use_calibration param; here default False
            pass

        # try to use px_per_meter if set (but default approach below)
        if (self.px_per_meter is not None) and (self.px_per_meter > 0):
            room_width_m = w / self.px_per_meter
            room_depth_m = max(1.0, room_width_m * 0.75)
        else:
            aspect = w / h if h != 0 else 1.0
            room_width_m = max(2.5, 3.5 * aspect)
            room_depth_m = self.assumed_depth_m

        room_area_m2 = room_width_m * room_depth_m
        room_volume_m3 = room_area_m2 * self.ceiling_height_m

        room_perimeter = 2*(room_width_m + room_depth_m)
        wall_surface_area_m2 = room_perimeter * self.ceiling_height_m
        degraded_fraction = area_perc / 100.0
        dust_mass_g = degraded_fraction * wall_surface_area_m2 * self.dust_per_m2_g
        pm25_mass_ug = dust_mass_g * 1_000_000.0 * self.pm25_fraction
        est_pm25_ug_m3 = pm25_mass_ug / room_volume_m3 if room_volume_m3 > 0 else 0.0

        # severity score (blend area, contours count)
        severity_score = min(100.0, (area_perc * 12.0) + (zones * 1.5))
        aqi_impact = min(100.0, severity_score * 0.75)
        if severity_score < 25:
            sev_text, sev_color = "Minor Touch-up", "green"
        elif severity_score < 60:
            sev_text, sev_color = "Repainting Recommended", "orange"
        else:
            sev_text, sev_color = "Major Restoration", "red"

        results.update({
            'area_perc': float(area_perc),
            'zones': int(zones),
            'highlighted_img': highlighted,
            'room_area_m2': float(room_area_m2),
            'room_volume_m3': float(room_volume_m3),
            'est_pm25_ug_m3': float(est_pm25_ug_m3),
            'severity_score': float(severity_score),
            'aqi_impact': float(aqi_impact),
            'severity_text': sev_text,
            'severity_color': sev_color,
            'surface': surface,
            'stain': stain
        })
        return results

    # ---------------- Misc / glue ----------------
    def on_image_frame_resize(self, event):
        self.display_image(self.last_results)

# -------------- Run --------------
if __name__ == "__main__":
    root = tk.Tk()
    app = PaintAnalyzerApp(root)
    root.mainloop()
