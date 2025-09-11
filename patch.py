import cv2
import numpy as np
from tkinter import Tk, Button, Label, filedialog
from PIL import Image, ImageTk

# --- Function to patch cracks (inpainting) ---
def patch_cracks(image_path):
    # Load image
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect cracks using threshold (edges)
    _, mask = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

    # Apply inpainting to fill cracks
    patched = cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA)
    return img, patched

# --- GUI functions ---
def open_image():
    global img_display, patched_display
    filepath = filedialog.askopenfilename(filetypes=[("Image Files", "*.png *.jpg *.jpeg")])
    if not filepath:
        return
    
    original, patched = patch_cracks(filepath)

    # Convert for Tkinter display
    orig_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    patched_rgb = cv2.cvtColor(patched, cv2.COLOR_BGR2RGB)

    orig_pil = Image.fromarray(orig_rgb)
    patched_pil = Image.fromarray(patched_rgb)

    img_display = ImageTk.PhotoImage(orig_pil)
    patched_display = ImageTk.PhotoImage(patched_pil)

    # Show images
    lbl_original.config(image=img_display)
    lbl_patched.config(image=patched_display)

# --- Main GUI Window ---
root = Tk()
root.title("Crack Patching AR (Inpainting)")

btn = Button(root, text="Open & Patch Image", command=open_image)
btn.pack()

lbl_original = Label(root, text="Original Image")
lbl_original.pack(side="left")

lbl_patched = Label(root, text="Patched Image")
lbl_patched.pack(side="right")

root.mainloop()
