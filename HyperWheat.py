import tkinter as tk
from tkinter import filedialog, messagebox
import torch
import torch.nn as nn
import tifffile as tiff
import joblib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import torchvision.models as models

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PCA_FILE = "models/pca_model.pkl"
PCA_COMPONENTS = 5
PARAMS = {
    "Yield": "models/best_model_shufflenet_v2_x2_0_GrainWeight.pth",
    "Gsw": "models/best_model_resnext50_32x4d_Gsw.pth",
    "PhiPS2": "models/best_model_squeezenet1_1_PhiPS2.pth"
}
ARCHS = {
    "Yield": "shufflenet_v2_x2_0",
    "Gsw": "resnext50_32x4d",
    "PhiPS2": "squeezenet1_1"
}

def get_model(arch, in_channels=PCA_COMPONENTS, num_outputs=1):
    if arch == "squeezenet1_1":
        model = models.squeezenet1_1(weights=None)
        model.features[0] = nn.Conv2d(in_channels, 64, kernel_size=3, stride=2)
        model.classifier[1] = nn.Conv2d(512, num_outputs, kernel_size=1)
        model.num_classes = num_outputs
    elif arch == "shufflenet_v2_x2_0":
        model = models.shufflenet_v2_x2_0(weights=None)
        model.conv1[0] = nn.Conv2d(in_channels, 24, kernel_size=3, stride=2, padding=1, bias=False)
        model.fc = nn.Linear(model.fc.in_features, num_outputs)
    elif arch == "resnext50_32x4d":
        model = models.resnext50_32x4d(weights=None)
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        model.fc = nn.Linear(model.fc.in_features, num_outputs)
    else:
        raise ValueError(f"Unknown architecture {arch}")
    return model

pca = joblib.load(PCA_FILE)
if hasattr(pca, "explained_variance_ratio_"):
    explained_var = pca.explained_variance_ratio_ * 100
elif hasattr(pca, "named_steps") and "pca" in pca.named_steps:
    explained_var = pca.named_steps["pca"].explained_variance_ratio_ * 100
else:
    explained_var = np.zeros(PCA_COMPONENTS)

def preprocess_image(img_path):
    cube = tiff.imread(img_path).astype("float32")
    h, w = cube.shape[1], cube.shape[2]
    flat = cube.reshape(cube.shape[0], -1).T
    reduced = pca.transform(flat)
    pca_images = reduced.T.reshape(PCA_COMPONENTS, h, w)
    tensor = torch.tensor(pca_images, dtype=torch.float32).unsqueeze(0)
    return tensor.to(DEVICE), pca_images, cube

def predict(img_path):
    x, pca_imgs, orig_cube = preprocess_image(img_path)
    results = {}
    for param in PARAMS:
        model = get_model(ARCHS[param]).to(DEVICE)
        model.load_state_dict(torch.load(PARAMS[param], map_location=DEVICE))
        model.eval()
        with torch.no_grad():
            y = model(x).cpu().numpy().flatten()[0]
        results[param] = float(y)
    return results, pca_imgs, orig_cube

class HyperspectralApp:
    def __init__(self, master):
        self.master = master
        master.title("HyperWheat")
        master.geometry("1200x700")

        self.left_frame = tk.Frame(master, padx=10, pady=10)
        self.left_frame.pack(side="left", fill="y")
        self.right_frame = tk.Frame(master, padx=10, pady=10, bg="white")
        self.right_frame.pack(side="right", fill="both", expand=True)

        tk.Label(self.left_frame, text="Load Hyperspectral Sample (.tiff)", font=("Segoe UI", 12)).pack(pady=10)
        self.path_var = tk.StringVar()
        tk.Entry(self.left_frame, textvariable=self.path_var, width=40).pack(pady=5)
        tk.Button(self.left_frame, text="Browse", command=self.browse_file, width=20).pack(pady=5)
        tk.Button(self.left_frame, text="Predict Parameters", command=self.run_prediction,
                  bg="#27882A", fg="white", font=("Segoe UI", 10, "bold"), width=20).pack(pady=20)
        self.result_label = tk.Label(self.left_frame, text="", font=("Consolas", 11), justify="left")
        self.result_label.pack(pady=10)

        self.canvas_frame = tk.Frame(self.right_frame)
        self.canvas_frame.pack(fill="both", expand=True)

        self.draw_placeholder_boxes()

    def draw_placeholder_boxes(self):
        """Draws white placeholder boxes with no labels (startup view)."""
        for widget in self.canvas_frame.winfo_children():
            widget.destroy()
        fig, axes = plt.subplots(PCA_COMPONENTS + 1, 1, figsize=(5, 10))
        for ax in axes:
            ax.imshow(np.ones((100, 100, 3)), vmin=0, vmax=1)
            ax.axis("off")
        plt.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def browse_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("TIFF files", "*.tiff"), ("All files", "*.*")])
        if file_path:
            self.path_var.set(file_path)

    def run_prediction(self):
        img_path = self.path_var.get().strip()
        if not img_path:
            messagebox.showwarning("No File", "Please select a hyperspectral image first.")
            return
        self.result_label.config(text="Processing...", fg="gray")
        self.master.update()

        try:
            results, pca_imgs, orig_cube = predict(img_path)
            text = "\n".join([f"{k:<15}: {v:.4f}" for k, v in results.items()])
            self.result_label.config(text=text, fg="black")

            for widget in self.canvas_frame.winfo_children():
                widget.destroy()

            total_imgs = 1 + PCA_COMPONENTS
            fig, axes = plt.subplots(total_imgs, 1, figsize=(5, 10))
            fig.subplots_adjust(bottom=0.05, top=0.95, hspace=0.4)

            if orig_cube.shape[0] >= 3:
                rgb = np.stack([orig_cube[24], orig_cube[46], orig_cube[84]], axis=-1)
                axes[0].imshow((rgb - rgb.min()) / (rgb.max() - rgb.min()), interpolation='nearest')
                axes[0].text(0.5, -0.15, "Original Image (RGB Approx.)", color="black",
                             fontsize=10, ha='center', va='top', transform=axes[0].transAxes)
            else:
                axes[0].imshow(orig_cube[0], cmap="gray", interpolation='nearest')
                axes[0].text(0.5, -0.15, "Original Image (Band 1)", color="black",
                             fontsize=10, ha='center', va='top', transform=axes[0].transAxes)
            axes[0].axis("off")

            for i in range(PCA_COMPONENTS):
                percent = explained_var[i] if i < len(explained_var) else 0
                axes[i + 1].imshow(pca_imgs[i], cmap="YlGn", interpolation='nearest')
                axes[i + 1].text(
                    0.5, -0.15,
                    f"PCA Component {i + 1} ({percent:.2f}%)",
                    color="black",
                    fontsize=10,
                    ha='center', va='top',
                    transform=axes[i + 1].transAxes
                )
                axes[i + 1].axis("off")

            canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed:\n{e}")
            self.draw_placeholder_boxes()


if __name__ == "__main__":
    root = tk.Tk()
    app = HyperspectralApp(root)
    root.mainloop()
