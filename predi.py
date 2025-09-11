import tkinter as tk
from tkinter import filedialog, ttk, Frame, Label, messagebox, simpledialog
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import cv2
import os
import csv
import math

# ----------------------------
# Configuration & defaults
# ----------------------------
IMG_SIZE = (160, 160)
MODEL_PATH = 'crack_classifier_model_v2.keras'
VALID_IMG_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]

# Default heuristics (editable in Settings dialog)
DEFAULT_CEILING_HEIGHT_M = 2.8      # meters
DEFAULT_DUST_PER_M2_G = 5.0         # grams per m² (dust deposit estimate)
DEFAULT_PM25_FRACTION = 0.30        # fraction of dust that is PM2.5 (by mass)

# UI Styling
BG_COLOR = "#f0f0f0"
FRAME_COLOR = "#ffffff"
FONT_TITLE = ("Helvetica", 16, "bold")
FONT_LABEL = ("Helvetica", 11)
FONT_BUTTON = ("Helvetica", 10, "bold")

# ----------------------------
# Application
# ----------------------------
class PaintAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Paint Quality, Room Estimator & AQI Impact Analyzer")
        self.root.geometry("1300x900")
        self.root.minsize(1000, 700)
        self.root.configure(bg=BG_COLOR)

        # Model & image attributes
        self.model = None
        self.original_pil_image = None
        self.batch_results = []

        # Settings (user configurable)
        self.ceiling_height_m = DEFAULT_CEILING_HEIGHT_M
        self.dust_per_m2_g = DEFAULT_DUST_PER_M2_G
        self.pm25_fraction = DEFAULT_PM25_FRACTION

        self.setup_styles()

        # Load model
        try:
            self.model = tf.keras.models.load_model(MODEL_PATH)
        except Exception as e:
            messagebox.showerror("Model Error", f"Error: Model not found or failed to load from '{MODEL_PATH}'\n{e}")
            self.root.destroy()
            return

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(expand=True, fill='both', padx=10, pady=10)

        self.tab1 = ttk.Frame(self.notebook, style='App.TFrame')
        self.tab2 = ttk.Frame(self.notebook, style='App.TFrame')
        self.notebook.add(self.tab1, text='Single Image Analyzer')
        self.notebook.add(self.tab2, text='Batch Folder Processor')

        self.create_single_image_tab()
        self.create_batch_processor_tab()
        self.create_top_menu()

    def setup_styles(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TNotebook', background=BG_COLOR, borderwidth=0)
        style.configure('TNotebook.Tab', background=BG_COLOR, padding=[10, 5], font=FONT_BUTTON)
        style.map('TNotebook.Tab', background=[('selected', FRAME_COLOR)])
        style.configure('App.TFrame', background=FRAME_COLOR)
        style.configure('TButton', font=FONT_BUTTON, padding=10)
        style.configure('TProgressbar', thickness=20, troughcolor=BG_COLOR, background='#0078d4')
        style.configure('Treeview', rowheight=25, font=FONT_LABEL)
        style.configure('Treeview.Heading', font=FONT_BUTTON)
        style.configure('TLabelframe', borderwidth=1, relief="solid", background=FRAME_COLOR)
        style.configure('TLabelframe.Label', font=FONT_LABEL, background=FRAME_COLOR)

    # -----------------------
    # Menu
    # -----------------------
    def create_top_menu(self):
        menubar = tk.Menu(self.root)
        tools_menu = tk.Menu(menubar, tearoff=0)
        tools_menu.add_command(label="Settings (Dust/PM2.5)", command=self.open_settings_dialog)
        menubar.add_cascade(label="Tools", menu=tools_menu)
        self.root.config(menu=menubar)

    def open_settings_dialog(self):
        try:
            dpm = simpledialog.askfloat("Dust per m² (grams)", "Enter estimated dust mass per m² (grams):", initialvalue=self.dust_per_m2_g)
            if dpm is not None:
                self.dust_per_m2_g = float(dpm)

            pm25f = simpledialog.askfloat("PM2.5 fraction", "Enter fraction of dust mass that is PM2.5 (0-1):", initialvalue=self.pm25_fraction)
            if pm25f is not None:
                self.pm25_fraction = float(pm25f)

            messagebox.showinfo("Settings saved", "Settings updated successfully.")
        except Exception as e:
            messagebox.showerror("Settings error", str(e))

    # -----------------------
    # Tabs UI
    # -----------------------
    def create_single_image_tab(self):
        self.tab1.rowconfigure(0, weight=1)
        self.tab1.columnconfigure(0, weight=3)
        self.tab1.columnconfigure(1, weight=2)

        # Left frame for image
        self.left_frame = Frame(self.tab1, bg='black', bd=2, relief=tk.SUNKEN)
        self.left_frame.grid(row=0, column=0, sticky='nsew', padx=(10, 5), pady=10)
        self.image_label = Label(self.left_frame, text="Select an image to analyze paint quality",
                                 font=FONT_TITLE, bg='black', fg='white')
        self.image_label.pack(expand=True, fill=tk.BOTH)
        self.left_frame.bind('<Configure>', self.on_image_frame_resize)

        # Right frame
        right_frame = Frame(self.tab1, bg=FRAME_COLOR)
        right_frame.grid(row=0, column=1, sticky='nsew', padx=(5, 10), pady=10)
        right_frame.rowconfigure(1, weight=1)
        right_frame.columnconfigure(0, weight=1)

        controls_frame = ttk.LabelFrame(right_frame, text="Controls")
        controls_frame.grid(row=0, column=0, sticky='ew', pady=(0, 10))
        controls_frame.columnconfigure(0, weight=1)

        ttk.Button(controls_frame, text="Select Image", command=self.run_single_image_analysis).grid(row=0, column=0, sticky='ew', padx=10, pady=10)
        self.condition_label = Label(controls_frame, text="Condition: -", font=FONT_TITLE, bg=FRAME_COLOR)
        self.condition_label.grid(row=1, column=0, pady=(0,5))
        self.confidence_label = Label(controls_frame, text="Confidence: -", font=FONT_LABEL, bg=FRAME_COLOR)
        self.confidence_label.grid(row=2, column=0, pady=(0,10))

        analysis_frame = ttk.LabelFrame(right_frame, text="Detailed Analysis")
        analysis_frame.grid(row=1, column=0, sticky='nsew')
        analysis_frame.columnconfigure(0, weight=1)

        self.area_label = Label(analysis_frame, text="Est. Degraded Area: -", font=FONT_LABEL, bg=FRAME_COLOR, anchor="w")
        self.area_label.pack(fill='x')
        self.zones_label = Label(analysis_frame, text="Degradation Zones: -", font=FONT_LABEL, bg=FRAME_COLOR, anchor="w")
        self.zones_label.pack(fill='x')
        self.room_area_label = Label(analysis_frame, text="Room Area (m²): -", font=FONT_LABEL, bg=FRAME_COLOR, anchor="w")
        self.room_area_label.pack(fill='x')
        self.room_volume_label = Label(analysis_frame, text="Room Volume (m³): -", font=FONT_LABEL, bg=FRAME_COLOR, anchor="w")
        self.room_volume_label.pack(fill='x')
        self.pm25_label = Label(analysis_frame, text="Estimated PM2.5 Increase (µg/m³): -", font=FONT_LABEL, bg=FRAME_COLOR, anchor="w")
        self.pm25_label.pack(fill='x')

        self.severity_label = Label(analysis_frame, text="-", font=FONT_LABEL, bg=FRAME_COLOR)
        self.severity_label.pack(pady=5)

        graphs_frame = Frame(analysis_frame, bg=FRAME_COLOR)
        graphs_frame.pack(fill='both', expand=True, padx=5, pady=5)
        self.fig, (self.ax_sev, self.ax_aqi) = plt.subplots(1, 2, figsize=(6, 2.8), dpi=90)
        self.fig.set_facecolor(FRAME_COLOR)
        self.fig.tight_layout(pad=3.0)
        self.canvas = FigureCanvasTkAgg(self.fig, master=graphs_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def create_batch_processor_tab(self):
        pass  # keep simple for now

    # -----------------------
    # Single image flow
    # -----------------------
    def run_single_image_analysis(self):
        filepath = filedialog.askopenfilename(title="Select an Image File", filetypes=[("Image Files", "*.jpg *.jpeg *.png *.webp")])
        if not filepath: return

        self.original_pil_image = Image.open(filepath)
        if self.original_pil_image.mode == 'RGBA':
            self.original_pil_image = self.original_pil_image.convert('RGB')

        results = self.process_single_image(filepath)
        self.update_single_image_ui(results)
        self.display_image(results)

    def update_single_image_ui(self, results):
        self.condition_label.config(text=f"Condition: {results['label']}", fg=results['color'])
        self.confidence_label.config(text=f"Confidence: {results['confidence']:.2f}%")

        self.area_label.config(text=f"Est. Degraded Area: {results['area_perc']:.2f}%")
        self.zones_label.config(text=f"Degradation Zones: {results['zones']}")
        self.room_area_label.config(text=f"Room Area (m²): {results['room_area_m2']:.2f}")
        self.room_volume_label.config(text=f"Room Volume (m³): {results['room_volume_m3']:.2f}")
        self.pm25_label.config(text=f"Estimated PM2.5 Increase (µg/m³): {results['est_pm25_ug_m3']:.1f}")
        self.severity_label.config(text=results['severity_text'], fg=results['severity_color'])

        for ax in [self.ax_sev, self.ax_aqi]:
            ax.clear()
            ax.set_facecolor(FRAME_COLOR)

        if results['label'] == "Degraded":
            self.ax_sev.barh(['Severity'], [results['severity_score']], color=results['severity_color'])
            self.ax_sev.set_xlim(0, 100)
            self.ax_sev.set_title("Problem Severity")

            aqi_baseline = 50
            aqi_est = aqi_baseline + results['aqi_impact']
            self.ax_aqi.bar(['Baseline', 'Estimated'], [aqi_baseline, aqi_est], edgecolor='black')
            self.ax_aqi.set_title("Est. AQI Impact")
        else:
            for ax in [self.ax_sev, self.ax_aqi]:
                ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes)

        self.canvas.draw()

    def display_image(self, results=None):
        if results and results.get('label') == 'Degraded' and results.get('highlighted_img') is not None:
            self.original_pil_image = Image.fromarray(cv2.cvtColor(results['highlighted_img'], cv2.COLOR_BGR2RGB))

        if not self.original_pil_image:
            return

        frame_width = self.left_frame.winfo_width()
        frame_height = self.left_frame.winfo_height()
        if frame_width <= 1 or frame_height <= 1: return

        img_copy = self.original_pil_image.copy()
        img_copy.thumbnail((frame_width - 10, frame_height - 10), Image.Resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(img_copy)
        self.image_label.config(image=img_tk, text="")
        self.image_label.image = img_tk

    def on_image_frame_resize(self, event):
        self.display_image()

    # -----------------------
    # Core processing
    # -----------------------
    def process_single_image(self, filepath):
        results = {'filepath': filepath}

        # Preprocess for classifier
        img_for_model = image.load_img(filepath, target_size=IMG_SIZE)
        img_array = image.img_to_array(img_for_model)
        img_batch = np.expand_dims(img_array, axis=0)
        prediction = self.model.predict(img_batch, verbose=0)
        score = float(prediction[0][0])

        if score > 0.5:
            results.update({'label': "Degraded", 'confidence': score * 100, 'color': 'red'})
        else:
            results.update({'label': "Good", 'confidence': (1 - score) * 100, 'color': 'green'})

        if results['label'] == "Degraded":
            # Edge detection to estimate degraded area %
            img = cv2.imread(filepath)
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)
            edges = cv2.Canny(blurred, 50, 150)

            results['area_perc'] = (np.count_nonzero(edges) / (edges.shape[0] * edges.shape[1])) * 100
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            results['zones'] = len(contours)

            mask = np.zeros_like(img)
            mask[edges != 0] = [0, 0, 255]
            results['highlighted_img'] = cv2.addWeighted(img, 0.8, mask, 1, 0)

            # ---- Ask ONLY for room dimensions ----
            length_m = simpledialog.askfloat("Room Length (m)", "Enter room length in meters:", initialvalue=5.0)
            width_m  = simpledialog.askfloat("Room Width (m)", "Enter room width in meters:", initialvalue=4.0)
            height_m = simpledialog.askfloat("Room Height (m)", "Enter ceiling height in meters:", initialvalue=3.0)

            if not length_m or not width_m or not height_m:
                length_m, width_m, height_m = 5.0, 4.0, 3.0

            # Room geometry
            room_area_m2 = length_m * width_m
            room_volume_m3 = room_area_m2 * height_m
            wall_area_m2 = 2 * height_m * (length_m + width_m)  # total wall surface

            results['room_area_m2'] = room_area_m2
            results['room_volume_m3'] = room_volume_m3

            # ---- Compare degraded area to total wall area ----
            degraded_fraction = results['area_perc'] / 100.0
            degraded_wall_area_m2 = degraded_fraction * wall_area_m2
            results['degraded_wall_area_m2'] = degraded_wall_area_m2

            # ---- Default assumptions (no user input) ----
            ach = 1.0             # 1 air change per hour
            c_out = 20.0          # outdoor PM2.5 µg/m³
            k = 0.0               # neglect deposition
            dust_per_m2_g = self.dust_per_m2_g
            pm25_fraction = self.pm25_fraction

            # Dust emission from degraded wall
            dust_mass_g = degraded_wall_area_m2 * dust_per_m2_g
            pm25_mass_ug = dust_mass_g * 1_000_000.0 * pm25_fraction  # g → µg

            # Convert to source emission rate over 1h (µg/s)
            G = pm25_mass_ug / 3600.0
            Q = (ach * room_volume_m3) / 3600.0  # m³/s

            if (Q + k * room_volume_m3) > 0:
                c_ss = (G + Q * c_out) / (Q + k * room_volume_m3)
            else:
                c_ss = c_out

            results['est_pm25_ug_m3'] = c_ss

            # ---- Convert to AQI ----
            def pm25_to_aqi(C):
                breakpoints = [
                    (0.0, 12.0, 0, 50),
                    (12.1, 35.4, 51, 100),
                    (35.5, 55.4, 101, 150),
                    (55.5, 150.4, 151, 200),
                    (150.5, 250.4, 201, 300),
                    (250.5, 500.4, 301, 500)
                ]
                for (Cl, Ch, Il, Ih) in breakpoints:
                    if C <= Ch:
                        return ((Ih - Il) / (Ch - Cl)) * (C - Cl) + Il
                return 500
            results['aqi_impact'] = pm25_to_aqi(c_ss)

            # ---- Severity ----
            severity_score = min(100, (results['area_perc'] * 15) + (results['zones'] * 1.5))
            results['severity_score'] = severity_score
            if severity_score < 25:
                results.update({'severity_text': "Minor Touch-up", 'severity_color': 'green'})
            elif severity_score < 60:
                results.update({'severity_text': "Repainting Recommended", 'severity_color': 'orange'})
            else:
                results.update({'severity_text': "Major Restoration", 'severity_color': 'red'})
        else:
            results.update({'area_perc': 0, 'zones': 0, 'severity_score': 0, 'aqi_impact': 0, 'severity_text': 'N/A',
                            'room_area_m2': 0, 'room_volume_m3': 0, 'degraded_wall_area_m2': 0, 'est_pm25_ug_m3': 0})

        return results


# ----------------------------
# Run the app
# ----------------------------
if __name__ == '__main__':
    root = tk.Tk()
    app = PaintAnalyzerApp(root)
    root.mainloop()
