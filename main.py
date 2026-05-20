from __future__ import annotations
import os, cv2, torch
from pathlib import Path
from typing import Tuple
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, SwinForImageClassification

MODEL_NAME = "microsoft/swin-tiny-patch4-window7-224"
INPUT_SIZE = 224
WINDOWS_PER_SIDE = 7
VIDEO_MAX_WIDTH = 960

# Untuk visualisasi saja
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def get_device() -> torch.device:
    return torch.device("cpu")

def load_model_and_processor(device: torch.device):
    print(f"[INFO]\t\t: Loading model...")
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = SwinForImageClassification.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()
    return model, processor

def topk_predictions(logits: torch.Tensor, k: int = 5):
    probs = torch.softmax(logits, dim=-1)
    vals, idx = torch.topk(probs, k=min(k, probs.shape[-1]), dim=-1)
    return idx[0].detach().cpu().numpy(), vals[0].detach().cpu().numpy()

def label_for_index(model: SwinForImageClassification, idx: int) -> str:
    label = model.config.id2label.get(int(idx), f"class_{idx}")
    return str(label)

def run_classification(
    model: SwinForImageClassification,
    processor: AutoImageProcessor,
    image: Image.Image,
    device: torch.device,
):
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model(**inputs)
        logits = outputs.logits

    idxs, probs = topk_predictions(logits, k=5)
    return int(idxs[0]), float(probs[0]), idxs, probs

# PREPROCESSING UNTUK VISUALISASI
def preprocess_visual(image: Image.Image) -> Tuple[Image.Image, np.ndarray, np.ndarray]:
    resized = image.resize((INPUT_SIZE, INPUT_SIZE))
    arr = np.array(resized).astype(np.float32)
    norm_visual = arr / 255.0
    return resized, arr.astype(np.uint8), norm_visual

# VISUALISASI
def plot_histogram(ax, arr: np.ndarray, normalized: bool = False) -> None:
    if normalized:
        bins = 50
        xlabel = "Pixel Value (0..1)"
    else:
        bins = 256
        xlabel = "Pixel Value (0..255)"

    ax.hist(arr[..., 0].ravel(), bins=bins, alpha=0.5, label="R")
    ax.hist(arr[..., 1].ravel(), bins=bins, alpha=0.5, label="G")
    ax.hist(arr[..., 2].ravel(), bins=bins, alpha=0.5, label="B")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Frequency")
    ax.legend()

def make_window_grid(image: Image.Image, windows_per_side: int = WINDOWS_PER_SIDE) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    step_x = w // windows_per_side
    step_y = h // windows_per_side

    for i in range(1, windows_per_side):
        x = i * step_x
        y = i * step_y
        draw.line((x, 0, x, h), fill=(255, 0, 0), width=2)
        draw.line((0, y, w, y), fill=(255, 0, 0), width=2)

    return out

def border_color(idx: int):
    palette = [
        (0, 200, 0),
        (240, 180, 0),
        (0, 140, 255),
        (255, 80, 80),
        (180, 0, 255),
        (0, 220, 220),
    ]
    return palette[idx % len(palette)]

def overlay_classification(image_bgr: np.ndarray, text: str, idx: int) -> np.ndarray:
    out = image_bgr.copy()
    h, w = out.shape[:2]
    color = border_color(idx)

    cv2.rectangle(out, (6, 6), (w - 6, h - 6), color, 4)

    panel_w = min(w - 20, 620)
    cv2.rectangle(out, (10, 10), (10 + panel_w, 64), color, -1)
    cv2.putText(
        out,
        text,
        (22, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    return out

# MODE IMAGE
def show_image_mode(
    model: SwinForImageClassification,
    processor: AutoImageProcessor,
    device: torch.device,
) -> None:
    path = input("Masukkan path gambar: ").strip().strip('"').strip("'")
    image = Image.open(path).convert("RGB")

    resized, arr, norm_visual = preprocess_visual(image)

    print("\n===== INFO CITRA =====")
    print("Original size     :", image.size)
    print("Resized size      :", resized.size)
    print("Array shape       :", arr.shape)
    print("Contoh pixel RGB  :", arr[0, 0].tolist())
    print("Normalized shape  :", norm_visual.shape)
    print("Contoh norm pixel :", norm_visual[0, 0].tolist())

    window_vis = make_window_grid(resized, WINDOWS_PER_SIDE)

    top1_idx, top1_prob, top5_idx, top5_prob = run_classification(model, processor, image, device)
    top1_name = label_for_index(model, top1_idx)

    print(f"\nPrediksi utama: {top1_name} | idx={top1_idx} | prob={top1_prob:.4f}")
    print("\nTop-5 prediksi:")
    for rank, (idx, prob) in enumerate(zip(top5_idx, top5_prob), start=1):
        print(f"{rank}. {label_for_index(model, int(idx))} | idx={int(idx)} | prob={float(prob):.4f}")

    resized_bgr = cv2.cvtColor(np.array(resized), cv2.COLOR_RGB2BGR)
    overlay_bgr = overlay_classification(
        resized_bgr,
        f"{top1_name}  ({top1_prob:.2%})",
        top1_idx,
    )
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(24, 16))

    gs = fig.add_gridspec(
        3, 6,
        hspace=0.45,
        wspace=0.35
    )

    ax1 = fig.add_subplot(gs[0, 0:2])
    ax1.imshow(image)
    ax1.set_title("Original Image")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 2:4])
    ax2.imshow(resized)
    ax2.set_title("Resized Image (224x224)")
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 4:6])
    ax3.imshow(norm_visual)
    ax3.set_title("Normalized Image (0..1)")
    ax3.axis("off")

    ax4 = fig.add_subplot(gs[1, 0:2])
    plot_histogram(ax4, arr, normalized=False)
    ax4.set_title("Histogram Before Normalization")

    ax5 = fig.add_subplot(gs[1, 3:6])
    plot_histogram(ax5, norm_visual, normalized=True)
    ax5.set_title("Histogram After Normalization")

    ax6 = fig.add_subplot(gs[2, 0:3])
    ax6.imshow(window_vis)
    ax6.set_title("Swin Concept")
    ax6.axis("off")

    ax7 = fig.add_subplot(gs[2, 3:6])
    ax7.imshow(overlay_rgb)
    ax7.set_title("Classification")
    ax7.axis("off")

    fig.suptitle(
        f"Top-1: {top1_name} | Probability: {top1_prob:.4f}",
        fontsize=18,
        y=0.98,
    )

    plt.show()

# MODE VIDEO / WEBCAM

def resize_keep_aspect(frame_bgr: np.ndarray, max_width: int = VIDEO_MAX_WIDTH) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w <= max_width:
        return frame_bgr
    scale = max_width / float(w)
    return cv2.resize(frame_bgr, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)

def process_frame(
    model: SwinForImageClassification,
    processor: AutoImageProcessor,
    frame_bgr: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    frame_bgr = resize_keep_aspect(frame_bgr, VIDEO_MAX_WIDTH)
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(frame_rgb)

    top1_idx, top1_prob, _, _ = run_classification(model, processor, pil, device)
    top1_name = label_for_index(model, top1_idx)

    out = overlay_classification(frame_bgr, f"{top1_name}  ({top1_prob:.2%})", top1_idx)
    cv2.putText(
        out,
        f"{frame_bgr.shape[1]}x{frame_bgr.shape[0]}",
        (12, out.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out

def show_video_mode(model: SwinForImageClassification, processor: AutoImageProcessor, device: torch.device) -> None:
    path = input("Masukkan path video: ").strip().strip('"').strip("'")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"[ERROR] Tidak bisa membuka video: {path}")
        return

    print("\nTekan 'q' atau ESC untuk keluar.\n")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        out = process_frame(model, processor, frame, device)
        cv2.imshow("Video Classification Demo", out)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()

def show_webcam_mode(model: SwinForImageClassification, processor: AutoImageProcessor, device: torch.device) -> None:
    cam_index_str = input("Masukkan index webcam [default 0]: ").strip()
    cam_index = int(cam_index_str) if cam_index_str else 0

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print(f"[ERROR] Tidak bisa membuka webcam index {cam_index}")
        return

    print("\nTekan 'q' atau ESC untuk keluar.\n")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Frame webcam tidak terbaca.")
            break

        out = process_frame(model, processor, frame, device)
        cv2.imshow("Webcam Classification Demo", out)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()

# MAIN
def main() -> None:
    print("=" * 65)
    print(f"\t\t\tPCD Tugas Akhir")
    print("=" * 65)
    print(f"[MODEL]\t\t: {MODEL_NAME}")
    try:
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    except Exception:
        pass

    device = get_device()

    try:
        model, processor = load_model_and_processor(device)
    except Exception as e:
        print(f"[ERROR] Gagal load model: {e}")
        return

    while True:
        print("\nPilih mode:")
        print("1. Input image")
        print("2. Input video")
        print("3. Input webcam")
        print("0. Keluar")

        choice = input("Masukkan pilihan: ").strip()

        if choice == "1":
            show_image_mode(model, processor, device)
        elif choice == "2":
            show_video_mode(model, processor, device)
        elif choice == "3":
            show_webcam_mode(model, processor, device)
        elif choice == "0":
            print("Selesai.")
            break
        else:
            print("Pilihan tidak valid.")


if __name__ == "__main__":
    main()
