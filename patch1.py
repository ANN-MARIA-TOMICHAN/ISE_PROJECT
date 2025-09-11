import tkinter as tk
from tkinter import filedialog, ttk, Frame, Label, messagebox
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image, ImageTk
import cv2
import os

# ----------------------------
# Configuration & defaults
# ----------------------------
IMG_SIZE = (160, 160)
MODEL_PATH = 'crack_classifier_model_v2.keras'
VALID_IMG_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"]

# UI Styling
BG_COLOR = "#f0f0f0"
FRAME_COLOR = "#ffffff"
FONT_TITLE = ("Helvetica", 16, "bold")
FONT_LABEL = ("Helvetica", 11)
FONT_BUTTON = ("Helvetica", 10, "bold")

# ----------------------------
# Crack patching utilities
# ----------------------------
def patch_cracks_array(img_bgr):
    """Detect cracks via thresholding and inpaint them."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    patched = cv2.inpaint(img_bgr, mask, 3, cv2.INPAINT_TELEA)
    return mask, patched

def detect_zones(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return len(contours)

def overlay_mask(img_bgr, mask):
    color_mask = np.zeros_like(img_bgr)
    color_mask[mask != 0] = [0, 0, 255]
    return cv2.addWeighted(img_bgr, 0.8, color_mask, 1.0, 0)

# ----------------------------
# Application
# ----------------------------
class PaintAnalyzerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Crack Classifier & Patching (Inpainting)")
        self.root.geometry("1200x800")
        self.root.minsize(900, 600)
        self.root.configure(bg=BG_COLOR)

        # Model & image attributes
        self.model = None
        self.original_img_bgr = None
        self.highlighted_pil = None
        self.patched_pil = None
        self.batch_results = []

        self.setup_styles()

        # Load model
        try:
            self.model = tf.keras.models.load_model(MODEL_PATH)
        except Exception as e:
            messagebox.showerror("Model Error", f"Error loading model from '{MODEL_PATH}'\n{e}")
            self.root.destroy()
            return

        self.notebook = ttk.Notebook(root)
        self.notebook.pack(expand=True, fill='both', padx=10, pady=10)

        self.tab1 = ttk.Frame(self.notebook, style='App.TFrame')
        self.tab2 = ttk.Frame(self.notebook, style='App.TFrame')
        self.notebook.add(self.tab1, text='Single Image')
        self.notebook.add(self.tab2, text='Batch Processor')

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
        style.configure('Treeview', rowheight=25, font=FONT_LABEL)
        style.configure('Treeview.Heading', font=FONT_BUTTON)

    # -----------------------
    # Menu
    # -----------------------
    def create_top_menu(self):
        menubar = tk.Menu(self.root)
        tools_menu = tk.Menu(menubar, tearoff=0)
        tools_menu.add_command(label="About", command=lambda: messagebox.showinfo("About", "This app classifies cracks and applies patching using OpenCV inpainting."))
        menubar.add_cascade(label="Tools", menu=tools_menu)
        self.root.config(menu=menubar)

    # -----------------------
    # Tabs UI
    # -----------------------
    def create_single_image_tab(self):
        self.tab1.rowconfigure(0, weight=1)
        self.tab1.columnconfigure(0, weight=1)
        self.tab1.columnconfigure(1, weight=1)

        # Left: original/highlighted
        self.left_frame = Frame(self.tab1, bg='black', bd=2, relief=tk.SUNKEN)
        self.left_frame.grid(row=0, column=0, sticky='nsew', padx=(10, 5), pady=10)
        Label(self.left_frame, text="Original / Highlighted", font=FONT_LABEL, bg='black', fg='white').pack(anchor='nw', padx=6, pady=4)
        self.image_label_orig = Label(self.left_frame, text="Select an image", font=FONT_TITLE, bg='black', fg='white')
        self.image_label_orig.pack(expand=True, fill=tk.BOTH)

        # Right: patched
        self.right_frame = Frame(self.tab1, bg='black', bd=2, relief=tk.SUNKEN)
        self.right_frame.grid(row=0, column=1, sticky='nsew', padx=(5, 10), pady=10)
        Label(self.right_frame, text="Patched (Inpainted)", font=FONT_LABEL, bg='black', fg='white').pack(anchor='nw', padx=6, pady=4)
        self.image_label_patched = Label(self.right_frame, text="Patched preview", font=FONT_TITLE, bg='black', fg='white')
        self.image_label_patched.pack(expand=True, fill=tk.BOTH)

        # Controls
        controls_frame = ttk.Frame(self.tab1)
        controls_frame.grid(row=1, column=0, columnspan=2, sticky='ew', padx=12, pady=(0, 10))
        controls_frame.columnconfigure(0, weight=1)
        ttk.Button(controls_frame, text="Select Image", command=self.run_single_image_analysis).grid(row=0, column=0, sticky='w', padx=2)

        self.condition_label = Label(controls_frame, text="Condition: -", font=FONT_TITLE, bg=FRAME_COLOR)
        self.condition_label.grid(row=0, column=1, padx=10)
        self.confidence_label = Label(controls_frame, text="Confidence: -", font=FONT_LABEL, bg=FRAME_COLOR)
        self.confidence_label.grid(row=0, column=2, padx=10)
        self.zones_label = Label(controls_frame, text="Crack Zones: -", font=FONT_LABEL, bg=FRAME_COLOR)
        self.zones_label.grid(row=0, column=3, padx=10)

        self.left_frame.bind('<Configure>', lambda e: self.display_images())
        self.right_frame.bind('<Configure>', lambda e: self.display_images())

    def create_batch_processor_tab(self):
        p_window = ttk.PanedWindow(self.tab2, orient=tk.VERTICAL)
        p_window.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        top_frame = ttk.Frame(p_window)
        p_window.add(top_frame, weight=2)
        top_frame.rowconfigure(1, weight=1)
        top_frame.columnconfigure(0, weight=1)

        controls_frame = ttk.Frame(top_frame)
        controls_frame.grid(row=0, column=0, sticky='ew', pady=(0,5))
        ttk.Button(controls_frame, text="Select Folder to Process", command=self.run_batch_processing).pack(side=tk.LEFT, padx=5, pady=5)

        results_frame = ttk.Frame(top_frame)
        results_frame.grid(row=1, column=0, sticky='nsew')
        results_frame.rowconfigure(0, weight=1)
        results_frame.columnconfigure(0, weight=1)
        cols = ('Filename', 'Condition', 'Confidence', 'Crack Zones')
        self.tree = ttk.Treeview(results_frame, columns=cols, show='headings')
        for col in cols:
            self.tree.heading(col, text=col)
            self.tree.column(col, width=180, anchor='center')
        self.tree.column('Filename', stretch=True)
        self.tree.grid(row=0, column=0, sticky='nsew')
        scrollbar = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscroll=scrollbar.set)
        scrollbar.grid(row=0, column=1, sticky='ns')

    # -----------------------
    # Single image flow
    # -----------------------
    def run_single_image_analysis(self):
        filepath = filedialog.askopenfilename(title="Select an Image File", filetypes=[("Image Files", "*.jpg *.jpeg *.png *.webp *.bmp")])
        if not filepath: return

        self.original_img_bgr = cv2.imread(filepath)
        if self.original_img_bgr is None:
            messagebox.showerror("Error", "Failed to read image.")
            return

        results = self.process_single_image(filepath)
        self.update_single_image_ui(results)
        self.display_images()

    def update_single_image_ui(self, results):
        self.condition_label.config(text=f"Condition: {results['label']}", fg=results['color'])
        self.confidence_label.config(text=f"Confidence: {results['confidence']:.2f}%")
        self.zones_label.config(text=f"Crack Zones: {results['zones']}")

        self.highlighted_pil = Image.fromarray(cv2.cvtColor(results['highlighted_img'], cv2.COLOR_BGR2RGB)) if results.get('highlighted_img') is not None else None
        self.patched_pil = Image.fromarray(cv2.cvtColor(results['patched_img'], cv2.COLOR_BGR2RGB)) if results.get('patched_img') is not None else None

    def display_images(self):
        # Left
        pil_left = self.highlighted_pil if self.highlighted_pil is not None else (Image.fromarray(cv2.cvtColor(self.original_img_bgr, cv2.COLOR_BGR2RGB)) if self.original_img_bgr is not None else None)
        if pil_left is not None:
            w = self.left_frame.winfo_width() or 600
            h = self.left_frame.winfo_height() or 400
            pil_disp = pil_left.copy()
            pil_disp.thumbnail((w-10, h-40))
            img_tk = ImageTk.PhotoImage(pil_disp)
            self.image_label_orig.config(image=img_tk, text="")
            self.image_label_orig.image = img_tk

        # Right
        if self.patched_pil is not None:
            w = self.right_frame.winfo_width() or 600
            h = self.right_frame.winfo_height() or 400
            pil_disp = self.patched_pil.copy()
            pil_disp.thumbnail((w-10, h-40))
            img_tk = ImageTk.PhotoImage(pil_disp)
            self.image_label_patched.config(image=img_tk, text="")
            self.image_label_patched.image = img_tk

    # -----------------------
    # Batch flow
    # -----------------------
    def run_batch_processing(self):
        folderpath = filedialog.askdirectory(title="Select Folder with Images")
        if not folderpath: return

        for i in self.tree.get_children(): self.tree.delete(i)
        self.batch_results.clear()

        image_files = [f for f in os.listdir(folderpath) if os.path.splitext(f)[1].lower() in VALID_IMG_EXTENSIONS]
        if not image_files:
            messagebox.showinfo("No Images Found", "The selected folder contains no valid image files.")
            return

        for filename in image_files:
            filepath = os.path.join(folderpath, filename)
            results = self.process_single_image(filepath)
            table_row = (os.path.basename(results['filepath']), results['label'], f"{results['confidence']:.2f}%", results['zones'])
            self.tree.insert("", "end", values=table_row)
            self.batch_results.append(results)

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

        img_bgr = cv2.imread(filepath)

        if results['label'] == "Degraded" and img_bgr is not None:
            mask, patched = patch_cracks_array(img_bgr)
            zones = detect_zones(mask)
            highlighted = overlay_mask(img_bgr, mask)

            results['zones'] = zones
            results['highlighted_img'] = highlighted
            results['patched_img'] = patched
        else:
            results['zones'] = 0
            results['highlighted_img'] = img_bgr
            results['patched_img'] = None

        return results

# ----------------------------
# Run the app
# ----------------------------
if __name__ == '__main__':
    root = tk.Tk()
    app = PaintAnalyzerApp(root)
    root.mainloop()
