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
DEFAULT_ASSUMED_DEPTH_M = 4.0       # fallback depth if no better estimate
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

        # Calibration: pixels per meter (None until calibrated)
        self.px_per_meter = None

        # Settings (user configurable)
        self.ceiling_height_m = DEFAULT_CEILING_HEIGHT_M
        self.assumed_depth_m = DEFAULT_ASSUMED_DEPTH_M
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
    # Menu / Settings / Cal
    # -----------------------
    def create_top_menu(self):
        menubar = tk.Menu(self.root)
        tools_menu = tk.Menu(menubar, tearoff=0)
        tools_menu.add_command(label="Settings (Ceiling/Dust/PM2.5)", command=self.open_settings_dialog)
        tools_menu.add_command(label="Calibration (reference object)", command=self.calibrate_popup)
        tools_menu.add_separator()
        tools_menu.add_command(label="About / Assumptions", command=self.show_assumptions)
        menubar.add_cascade(label="Tools", menu=tools_menu)
        self.root.config(menu=menubar)

    def open_settings_dialog(self):
        # Dialog inputs for the main heuristic parameters
        try:
            ch = simpledialog.askfloat("Ceiling height (m)", "Enter ceiling height in meters:", initialvalue=self.ceiling_height_m)
            if ch is not None:
                self.ceiling_height_m = float(ch)

            ad = simpledialog.askfloat("Assumed room depth (m)", "Enter assumed room depth (m) (used if calibration not available):", initialvalue=self.assumed_depth_m)
            if ad is not None:
                self.assumed_depth_m = float(ad)

            dpm = simpledialog.askfloat("Dust per m² (grams)", "Enter estimated dust mass generated per m² (grams):", initialvalue=self.dust_per_m2_g)
            if dpm is not None:
                self.dust_per_m2_g = float(dpm)

            pm25f = simpledialog.askfloat("PM2.5 fraction", "Enter fraction of dust mass that contributes to PM2.5 (0-1):", initialvalue=self.pm25_fraction)
            if pm25f is not None:
                self.pm25_fraction = float(pm25f)

            messagebox.showinfo("Settings saved", "Settings updated successfully.")
        except Exception as e:
            messagebox.showerror("Settings error", str(e))

    def show_assumptions(self):
        txt = (
            "Assumptions & notes:\n\n"
            "- Room dimensions are heuristics. Calibration improves accuracy.\n"
            "- Calibration expects the user to click two points representing a known-width object in the image (e.g., A4 paper width = 0.210 m).\n"
            "- Dust and PM2.5 calculations are approximate mass-based estimates.\n            ")
        messagebox.showinfo("Assumptions", txt)

    # -----------------------
    # Calibration window
    # -----------------------
    def calibrate_popup(self):
        # Let user pick an image then click two points on the image (left mouse) to measure known width (in cm)
        img_path = filedialog.askopenfilename(title="Select calibration image (photo containing a known-width object)",
                                              filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp *.bmp")])
        if not img_path:
            return

        # Ask the real world width of the object in centimeters
        real_cm = simpledialog.askfloat("Reference object width (cm)", "Enter the real object width in centimeters (e.g., A4 width = 21.0):", initialvalue=21.0)
        if real_cm is None or real_cm <= 0:
            messagebox.showwarning("Cancelled", "Calibration cancelled or invalid width provided.")
            return

        # Load image with OpenCV and let user click two points
        img = cv2.imread(img_path)
        clone = img.copy()
        pts = []

        def click_event(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                pts.append((x, y))
                # Draw visual marker
                cv2.circle(clone, (x, y), 4, (0, 255, 0), -1)
                if len(pts) >= 2:
                    cv2.line(clone, pts[-2], pts[-1], (0, 255, 0), 2)
                cv2.imshow("Calibration - click two points on known-width object (ESC to cancel)", clone)

        cv2.imshow("Calibration - click two points on known-width object (ESC to cancel)", clone)
        cv2.setMouseCallback("Calibration - click two points on known-width object (ESC to cancel)", click_event)

        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC pressed: cancel
                pts = []
                break
            if len(pts) >= 2:
                break

        cv2.destroyAllWindows()

        if len(pts) < 2:
            messagebox.showinfo("Calibration cancelled", "No points selected. Calibration was not set.")
            return

        # compute pixel distance between points
        (x1, y1), (x2, y2) = pts[0], pts[1]
        pixel_dist = math.hypot(x2 - x1, y2 - y1)
        # px per meter = (pixels) / (meters)
        meters = real_cm / 100.0
        self.px_per_meter = pixel_dist / meters if meters > 0 else None

        if self.px_per_meter is not None and self.px_per_meter > 0:
            messagebox.showinfo("Calibration done", f"Calibration saved: {self.px_per_meter:.2f} px/m")
        else:
            messagebox.showwarning("Calibration failed", "Unable to compute valid scale from selected points.")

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

        # Right frame for controls/analysis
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
        analysis_frame.rowconfigure(4, weight=1)

        metrics_frame = Frame(analysis_frame, bg=FRAME_COLOR)
        metrics_frame.grid(row=0, column=0, sticky='ew', padx=10, pady=10)
        self.area_label = Label(metrics_frame, text="Est. Degraded Area: -", font=FONT_LABEL, bg=FRAME_COLOR, anchor="w")
        self.area_label.pack(fill='x')
        self.zones_label = Label(metrics_frame, text="Degradation Zones: -", font=FONT_LABEL, bg=FRAME_COLOR, anchor="w")
        self.zones_label.pack(fill='x')
        self.room_area_label = Label(metrics_frame, text="Estimated Room Area (m²): -", font=FONT_LABEL, bg=FRAME_COLOR, anchor="w")
        self.room_area_label.pack(fill='x')
        self.pm25_label = Label(metrics_frame, text="Estimated PM2.5 Increase (µg/m³): -", font=FONT_LABEL, bg=FRAME_COLOR, anchor="w")
        self.pm25_label.pack(fill='x')

        Label(analysis_frame, text="Severity & Action", font=("Helvetica", 12, "bold"), bg=FRAME_COLOR).grid(row=1, column=0, pady=(10,0))
        self.severity_label = Label(analysis_frame, text="-", font=FONT_LABEL, bg=FRAME_COLOR)
        self.severity_label.grid(row=2, column=0, pady=(0, 10))

        graphs_frame = Frame(analysis_frame, bg=FRAME_COLOR)
        graphs_frame.grid(row=4, column=0, sticky='nsew', padx=5, pady=5)
        self.fig, (self.ax_sev, self.ax_aqi) = plt.subplots(1, 2, figsize=(6, 2.8), dpi=90)
        self.fig.set_facecolor(FRAME_COLOR)
        self.fig.tight_layout(pad=3.0)
        self.canvas = FigureCanvasTkAgg(self.fig, master=graphs_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        Label(analysis_frame, text="Disclaimer: Analysis is a simulation.", font=("Helvetica", 8, "italic"), fg="gray", bg=FRAME_COLOR).grid(row=5, column=0, sticky="ew", padx=10, pady=5)

    def create_batch_processor_tab(self):
        p_window = ttk.PanedWindow(self.tab2, orient=tk.VERTICAL)
        p_window.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        top_frame = ttk.Frame(p_window)
        p_window.add(top_frame, weight=2)
        top_frame.rowconfigure(2, weight=1)
        top_frame.columnconfigure(0, weight=1)

        controls_frame = Frame(top_frame, bg=FRAME_COLOR)
        controls_frame.grid(row=0, column=0, sticky='ew', pady=(0,5))
        ttk.Button(controls_frame, text="Select Folder to Analyze", command=self.run_batch_processing).pack(side=tk.LEFT, padx=5, pady=5)
        self.export_button = ttk.Button(controls_frame, text="Export Results to CSV", command=self.export_to_csv, state=tk.DISABLED)
        self.export_button.pack(side=tk.LEFT, padx=5, pady=5)

        progress_frame = Frame(top_frame, bg=FRAME_COLOR)
        progress_frame.grid(row=1, column=0, sticky='ew', pady=5, padx=5)
        progress_frame.columnconfigure(0, weight=1)
        self.batch_progress = ttk.Progressbar(progress_frame)
        self.batch_progress.grid(row=0, column=0, sticky='ew')
        self.batch_status_label = Label(progress_frame, text="Status: Idle", anchor="w", bg=FRAME_COLOR, font=FONT_LABEL)
        self.batch_status_label.grid(row=0, column=1, padx=10)

        results_frame = Frame(top_frame)
        results_frame.grid(row=2, column=0, sticky='nsew')
        results_frame.rowconfigure(0, weight=1)
        results_frame.columnconfigure(0, weight=1)
        cols = ('Filename', 'Condition', 'Confidence', 'Degraded Area (%)', 'Severity', 'Room Area (m2)', 'Est. PM2.5 (µg/m3)')
        self.tree = ttk.Treeview(results_frame, columns=cols, show='headings')
        for col in cols:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=150, anchor='center')
        self.tree.column('Filename', stretch=True)
        self.tree.grid(row=0, column=0, sticky='nsew')
        scrollbar = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscroll=scrollbar.set)
        scrollbar.grid(row=0, column=1, sticky='ns')

        dashboard_frame = ttk.LabelFrame(p_window, text="Batch Analysis Dashboard")
        p_window.add(dashboard_frame, weight=3)
        self.dashboard_fig = plt.figure(figsize=(12, 6), dpi=80, facecolor=FRAME_COLOR)
        self.dashboard_canvas = FigureCanvasTkAgg(self.dashboard_fig, master=dashboard_frame)
        self.dashboard_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.update_batch_summary_dashboard()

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

        for ax in [self.ax_sev, self.ax_aqi]:
            ax.clear()
            ax.set_facecolor(FRAME_COLOR)

        if results['label'] == "Degraded":
            self.area_label.config(text=f"Est. Degraded Area: {results['area_perc']:.3f}%")
            self.zones_label.config(text=f"Degradation Zones: {results['zones']}")
            self.room_area_label.config(text=f"Estimated Room Area (m²): {results['room_area_m2']:.2f}")
            self.pm25_label.config(text=f"Estimated PM2.5 Increase (µg/m³): {results['est_pm25_ug_m3']:.1f}")
            self.severity_label.config(text=f"{results['severity_text']}", fg=results['severity_color'])

            self.ax_sev.barh(['Severity'], [results['severity_score']], color=results['severity_color'])
            self.ax_sev.set_xlim(0, 100)
            self.ax_sev.set_title("Problem Severity", fontdict={'fontsize': 10})

            # AQI chart: baseline vs estimated (simple proxy)
            aqi_baseline = 50
            aqi_est = aqi_baseline + (results['est_pm25_ug_m3'] / 12.0) * 25.0
            self.ax_aqi.bar(['Baseline', 'Estimated'], [aqi_baseline, aqi_est], edgecolor='black')
            self.ax_aqi.set_title("Est. AQI Impact (proxy)", fontdict={'fontsize': 10})
            for i, v in enumerate([aqi_baseline, aqi_est]): self.ax_aqi.text(i, v + 2, f"{v:.1f}", ha='center')
        else:
            self.area_label.config(text="Est. Degraded Area: N/A")
            self.zones_label.config(text="Degradation Zones: N/A")
            self.room_area_label.config(text="Estimated Room Area (m²): N/A")
            self.pm25_label.config(text="Estimated PM2.5 Increase (µg/m³): N/A")
            self.severity_label.config(text="No Action Needed", fg='green')
            for ax in [self.ax_sev, self.ax_aqi]: ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes)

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
    # Batch flow
    # -----------------------
    def run_batch_processing(self):
        folderpath = filedialog.askdirectory(title="Select Folder with Images")
        if not folderpath: return

        # Ask user whether to use current calibration or rely on assumed depth
        use_cal = False
        if self.px_per_meter is not None:
            use_cal = messagebox.askyesno("Calibration available", "A calibration scale is available. Use calibration for size estimation?")
        else:
            if not messagebox.askokcancel("No calibration", "No calibration scale set. Estimates will use heuristics. Set calibration from Tools > Calibration?"):
                return

        # Let user override settings quickly
        try:
            ch = simpledialog.askfloat("Ceiling height (m)", "Enter ceiling height in meters:", initialvalue=self.ceiling_height_m)
            if ch is not None: self.ceiling_height_m = float(ch)
            ad = simpledialog.askfloat("Assumed room depth (m)", "Enter assumed room depth (m) (used if calibration not used):", initialvalue=self.assumed_depth_m)
            if ad is not None: self.assumed_depth_m = float(ad)
            dpm = simpledialog.askfloat("Dust per m² (grams)", "Enter estimated dust mass per m² (grams):", initialvalue=self.dust_per_m2_g)
            if dpm is not None: self.dust_per_m2_g = float(dpm)
            pm25f = simpledialog.askfloat("PM2.5 fraction", "Enter fraction of dust mass that is PM2.5 (0-1):", initialvalue=self.pm25_fraction)
            if pm25f is not None: self.pm25_fraction = float(pm25f)
        except Exception:
            messagebox.showwarning("Settings", "Invalid input for settings. Using defaults.")

        self.export_button.config(state=tk.DISABLED)
        for i in self.tree.get_children(): self.tree.delete(i)
        self.batch_results.clear()

        image_files = [f for f in os.listdir(folderpath) if os.path.splitext(f)[1].lower() in VALID_IMG_EXTENSIONS]
        total_files = len(image_files)
        if total_files == 0:
            messagebox.showinfo("No Images Found", "The selected folder contains no valid image files.")
            return

        self.batch_progress['maximum'] = total_files

        for i, filename in enumerate(image_files):
            filepath = os.path.join(folderpath, filename)
            results = self.process_single_image(filepath, use_calibration=use_cal)
            area_str = f"{results.get('area_perc', 0):.3f}" if 'area_perc' in results else "N/A"
            severity_str = results.get('severity_text', 'N/A')
            room_area_str = f"{results.get('room_area_m2', 0):.2f}"
            pm25_str = f"{results.get('est_pm25_ug_m3', 0):.1f}"
            table_row = (os.path.basename(results['filepath']), results['label'], f"{results['confidence']:.2f}%", area_str, severity_str, room_area_str, pm25_str)
            self.tree.insert("", "end", values=table_row)
            self.batch_results.append(results)

            self.batch_progress['value'] = i + 1
            self.batch_status_label.config(text=f"Status: Processing {i+1}/{total_files}...")
            self.root.update_idletasks()

        self.batch_status_label.config(text=f"Status: Done! Processed {total_files} images.")
        self.export_button.config(state=tk.NORMAL)
        self.update_batch_summary_dashboard()

    def update_batch_summary_dashboard(self):
        self.dashboard_fig.clear()
        if not self.batch_results:
            self.dashboard_fig.text(0.5, 0.5, 'No data to display.\nSelect a folder to begin analysis.', ha='center', va='center', fontsize=14, color='gray')
            self.dashboard_canvas.draw()
            return

        labels = [res['label'] for res in self.batch_results]
        degraded_results = [res for res in self.batch_results if res['label'] == 'Degraded']

        self.dashboard_fig.subplots_adjust(wspace=0.4, hspace=0.6, top=0.92, bottom=0.08)
        ax1 = self.dashboard_fig.add_subplot(2, 3, 1)
        ax2 = self.dashboard_fig.add_subplot(2, 3, 2)
        ax3 = self.dashboard_fig.add_subplot(2, 3, 3)
        ax4 = self.dashboard_fig.add_subplot(2, 3, 4)
        ax5 = self.dashboard_fig.add_subplot(2, 3, 5)
        ax6 = self.dashboard_fig.add_subplot(2, 3, 6)

        for ax in [ax1, ax2, ax3, ax4, ax5, ax6]: ax.set_facecolor(FRAME_COLOR)

        ax1.pie([labels.count('Degraded'), labels.count('Good')], labels=['Degraded', 'Good'], autopct='%1.1f%%', startangle=90)
        ax1.set_title('Overall Condition Breakdown', fontsize=12, weight='bold')

        if degraded_results:
            severity_texts = [res['severity_text'] for res in degraded_results]
            areas = [res['area_perc'] for res in degraded_results]
            pm25s = [res['est_pm25_ug_m3'] for res in degraded_results]
            room_areas = [res['room_area_m2'] for res in degraded_results]

            severity_counts = {'Minor': severity_texts.count('Minor Touch-up'), 'Medium': severity_texts.count('Repainting Recommended'), 'Major': severity_texts.count('Major Restoration')}
            ax2.bar(severity_counts.keys(), severity_counts.values())
            ax2.set_title('Severity of Degraded Walls', fontsize=12, weight='bold')

            ax3.hist(areas, bins=8)
            ax3.set_title('Degraded Area Distribution', fontsize=12, weight='bold')
            ax3.set_xlabel('Area %')

            ax4.scatter(room_areas, pm25s, alpha=0.6)
            ax4.set_title('Room Area vs Est. PM2.5 Increase', fontsize=12, weight='bold')
            ax4.set_xlabel('Room Area (m²)'); ax4.set_ylabel('PM2.5 Increase (µg/m³)')

            ax5.boxplot(pm25s, vert=False)
            ax5.set_title('PM2.5 Increase Distribution (µg/m³)')

            ax6.bar(range(len(pm25s)), pm25s)
            ax6.set_title('Estimated PM2.5 per Degraded Image')
            ax6.set_xlabel('Image Index'); ax6.set_ylabel('µg/m³')
        else:
            for ax in [ax2, ax3, ax4, ax5, ax6]: ax.text(0.5, 0.5, 'No degraded images found.', ha='center', transform=ax.transAxes)

        self.dashboard_canvas.draw()

    def export_to_csv(self):
        if not self.batch_results: return
        filepath = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")], title="Save Report As")
        if not filepath: return

        headers = ['filename', 'condition', 'confidence_pct', 'degraded_area_pct', 'degradation_zones',
                   'severity_score', 'severity_action', 'estimated_aqi_impact', 'room_area_m2', 'room_volume_m3', 'est_pm25_ug_m3']
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for res in self.batch_results:
                row = [os.path.basename(res.get('filepath', 'N/A')), res.get('label', 'N/A'),
                       res.get('confidence', 0), res.get('area_perc', 0), res.get('zones', 0),
                       res.get('severity_score', 0), res.get('severity_text', 'N/A'), res.get('aqi_impact', 0),
                       res.get('room_area_m2', 0), res.get('room_volume_m3', 0), res.get('est_pm25_ug_m3', 0)]
                writer.writerow(row)
        messagebox.showinfo("Success", f"Report saved to {filepath}")

    # -----------------------
    # Core processing
    # -----------------------
    def process_single_image(self, filepath, use_calibration=False):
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

        # If degraded, compute edges/area/zones and then room/pollution metrics
        if results['label'] == "Degraded":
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

            # ---------------- Room estimation ----------------
            h, w = img.shape[:2]

            if use_calibration and (self.px_per_meter is not None) and self.px_per_meter > 0:
                # Convert image width (pixels) to physical width (meters)
                room_width_m = w / self.px_per_meter
                # For depth, attempt to estimate from aspect ratio or use assumed depth
                # Here we use depth = width * 0.75 as a reasonable guess (can be changed in settings)
                room_depth_m = max(1.0, room_width_m * 0.75)
            else:
                # fallback heuristic using aspect ratio (original approach)
                aspect = w / h if h != 0 else 1.0
                room_width_m = max(2.5, 3.5 * aspect)
                room_depth_m = self.assumed_depth_m

            room_area_m2 = room_width_m * room_depth_m
            room_volume_m3 = room_area_m2 * self.ceiling_height_m

            results['room_area_m2'] = room_area_m2
            results['room_volume_m3'] = room_volume_m3

            # ---------------- Pollution estimation ----------------
            room_perimeter = 2 * (room_width_m + room_depth_m)
            wall_surface_area_m2 = room_perimeter * self.ceiling_height_m
            degraded_fraction = results['area_perc'] / 100.0
            dust_mass_g = degraded_fraction * wall_surface_area_m2 * self.dust_per_m2_g

            pm25_mass_ug = dust_mass_g * 1000.0 * self.pm25_fraction  # convert g -> mg -> µg (g*1000=mg; *1000=µg) -> but using g*1000 gives mg; we use g*1000 to get mg then *1000 to get µg -> net *1_000_000
            # Correction: g -> µg is *1_000_000
            pm25_mass_ug = dust_mass_g * 1_000_000.0 * self.pm25_fraction

            est_pm25_ug_m3 = pm25_mass_ug / room_volume_m3 if room_volume_m3 > 0 else 0.0
            results['est_pm25_ug_m3'] = est_pm25_ug_m3

            # Severity/AQI mapping (same heuristic)
            severity_score = min(100, (results['area_perc'] * 15) + (results['zones'] * 1.5))
            results['severity_score'] = severity_score
            results['aqi_impact'] = min(100, severity_score * 0.75)

            if severity_score < 25:
                results.update({'severity_text': "Minor Touch-up", 'severity_color': 'green'})
            elif severity_score < 60:
                results.update({'severity_text': "Repainting Recommended", 'severity_color': 'orange'})
            else:
                results.update({'severity_text': "Major Restoration", 'severity_color': 'red'})
        else:
            # Good condition default fields
            results.update({'area_perc': 0, 'zones': 0, 'severity_score': 0, 'aqi_impact': 0, 'severity_text': 'N/A',
                            'room_area_m2': 0, 'room_volume_m3': 0, 'est_pm25_ug_m3': 0})

        return results

# ----------------------------
# Run the app
# ----------------------------
if __name__ == '__main__':
    root = tk.Tk()
    app = PaintAnalyzerApp(root)
    root.mainloop()
