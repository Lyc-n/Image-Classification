# Image Classification Demo with Swin Transformer

Demo aplikasi klasifikasi gambar menggunakan:

- Swin Transformer
- Hugging Face Transformers
- OpenCV
- PyTorch

Program dapat melakukan:

- Image Classification
- Video Classification
- Webcam Classification

dengan visualisasi preprocessing seperti:

- Resize
- Normalization
- RGB Histogram
- Swin Window Partition
- Classification Overlay

# Preview

![InputImage](assets/doc/ss1.png)

![InputVideo](assets/doc/ss3.png)

![InputWebcam](assets/doc/ss5.png)

# Model

Model yang digunakan:

```python
microsoft/swin-tiny-patch4-window7-224
```

Model akan otomatis didownload dari Hugging Face saat pertama kali dijalankan.

---

# System Requirements

## Minimum

- Python 3.10+
- RAM 4 GB
- CPU Dual Core

## Recommended

- Python 3.11+
- RAM 8 GB

---

# Installation

## Clone Repository

```bash
git clone https://github.com/Lyc-n/Image-Classification.git
cd Image-Classification
```

---

## Create Virtual Environment

### Linux / macOS

```bash
python -m venv venv
source venv/bin/activate
```

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Run Program

```bash
python main.py
```

---

# Menu

Saat program dijalankan:

```text
1. Input image
2. Input video
3. Input webcam
0. Exit
```

---

# Example

## Image Mode

Masukkan path gambar:

```text
assets/shoes.jpg
```

## Video Mode

Masukkan path video:

```text
assets/animal.mp4
```

---

# Output

Program akan menampilkan:

- Top-1 prediction
- Top-5 predictions
- Probability score
- Histogram visualization
- Swin partition visualization

---

# Libraries Used

- PyTorch
- Transformers
- OpenCV
- NumPy
- Matplotlib
- Pillow

---

# Notes

- Model pertama kali dijalankan akan mendownload file model dari Hugging Face.
- Koneksi internet diperlukan saat download model pertama kali.
- Setelah model tersimpan di cache, program bisa dijalankan offline.
