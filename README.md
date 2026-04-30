# 🫁 Lung Segmentation using U-Net (PyTorch)

## 📌 Overview

This project focuses on **lung segmentation from medical images** using a **U-Net deep learning architecture** built with PyTorch.

The model performs **pixel-wise segmentation**, predicting lung regions from chest X-ray or CT scan images.

This is an **end-to-end deep learning pipeline** including:
- Data preprocessing
- Custom dataset handling
- U-Net model implementation
- Training & evaluation (IoU & Dice Score)
- Prediction and mask generation

---

## 🚀 Features

- U-Net architecture for image segmentation
- Pixel-wise binary mask prediction
- Evaluation using **IoU** and **Dice Score**
- Custom PyTorch Dataset & DataLoader
- Modular project structure (`src/`)
- GPU support (CUDA)
- Automatic saving of:
  - Model checkpoints
  - Training plots
  - Predicted masks

---

## 📂 Project Structure

```text
lung-segmentation-unet/
│
├── src/
│   ├── dataset.py        # Dataset and DataLoader
│   ├── model.py          # U-Net architecture
│   ├── train.py          # Training pipeline
│   ├── utils.py          # Metrics & plotting
│   └── predict.py        # Prediction script
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🧠 Model Architecture

- Model: **U-Net**
- Encoder (Downsampling):
  - Convolution + BatchNorm + ReLU
  - MaxPooling
- Bottleneck layer
- Decoder (Upsampling):
  - Transposed Convolutions
  - Skip Connections
- Output:
  - Binary segmentation mask (1 channel)

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/lung-segmentation-unet.git
cd lung-segmentation-unet
```

### 2. Create virtual environment

```bash
python -m venv venv
```

Activate:

**Mac/Linux**
```bash
source venv/bin/activate
```

**Windows**
```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🏋️ Training the Model

Make sure your dataset is structured like this:

```text
data/
├── train/
│   ├── images/
│   └── masks/
│
└── test/
    ├── images/
    └── masks/
```

Run training:

```bash
python src/train.py
```

After training, the model will be saved in:

```text
models/lung_unet_model.pth
```

---

## 🔍 Prediction

Run prediction:

```bash
python src/predict.py
```

Predicted masks will be saved in:

```text
outputs/predicted_masks/
```

Each image will have a corresponding predicted mask:

```text
pred_mask_image1.png
pred_mask_image2.png
```

---

## 📊 Evaluation Metrics

The model is evaluated using:

- 📦 **IoU (Intersection over Union)**
- 🎯 **Dice Score**
- 📉 Training and Test Loss

---

## 📊 Data Preprocessing

- Resize images to 256×256
- Convert images to tensors
- Normalize pixel values
- Convert masks to binary format

---

## 🛠️ Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- PIL
- Matplotlib

---

