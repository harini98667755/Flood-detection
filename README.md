# AISEHack Phase-2 – Satellite Image Segmentation

## Overview
This project implements a deep learning pipeline for multi-class semantic segmentation of satellite imagery. The objective is to generate accurate pixel-level masks from multi-channel satellite images and encode them into Run Length Encoding (RLE) format for submission.

The model is based on a U-Net++ architecture with a ResNeSt backbone and is trained using modern optimization techniques including mixed precision training, cosine annealing learning rate scheduling, and early stopping.

---

## Project Structure

```
.
├── notebook.ipynb
├── README.md
├── data/
│   ├── train/
│   ├── val/
│   ├── prediction/
│   └── split/
│       ├── train.txt
│       ├── val.txt
│       └── pred.txt
```

---

## Model Architecture

Segmentation Network  
- Architecture: **U-Net++**  
- Encoder Backbone: **ResNeSt-50 (timm-resnest50d)**  
- Input Channels: **8**  
- Output Classes: **3**

U-Net++ improves segmentation accuracy by using nested skip connections between encoder and decoder layers, allowing better feature fusion.

---

## Key Features

- Multi-channel satellite image processing
- U-Net++ segmentation architecture
- ResNeSt backbone encoder
- Mixed precision training (AMP)
- Cosine Annealing Warm Restarts learning rate scheduler
- Early stopping to prevent overfitting
- PyTorch Dataset and DataLoader pipeline
- RLE mask generation for competition submission

---

## Installation

Install the required dependencies:

```bash
pip install torch torchvision
pip install segmentation-models-pytorch
pip install timm
pip install tifffile
pip install imagecodecs
pip install opencv-python
pip install tqdm
```

---

## Configuration

Main training parameters used in the experiment:

| Parameter | Value |
|-----------|------|
| Image Size | 512 |
| Epochs | 100 |
| Batch Size | 4 |
| Learning Rate | 3e-4 |
| Input Channels | 8 |
| Output Classes | 3 |
| Architecture | U-Net++ |
| Encoder | ResNeSt-50 |

---

## Training Pipeline

1. Load dataset IDs  
2. Read multi-channel TIFF satellite images  
3. Apply preprocessing and normalization  
4. Train segmentation model  
5. Validate using IoU metric  
6. Save the best performing model checkpoint  

Training uses:

- Adam optimizer  
- CosineAnnealingWarmRestarts scheduler  
- Automatic Mixed Precision (AMP)

---

## Inference Pipeline

During inference:

1. Load prediction images  
2. Perform forward pass through trained model  
3. Generate predicted segmentation masks  
4. Convert masks to Run Length Encoding (RLE)  
5. Export results for submission  

---

## Reproducibility

Random seeds are fixed for reproducibility.

```python
SEED = 42
```

This ensures consistent training results across runs.

---

## Example Usage

Run training:

```bash
python train.py
```

Run inference:

```bash
python inference.py
```

---

## Results

The trained model generates multi-class segmentation masks which are encoded using Run Length Encoding (RLE) for evaluation in the competition.

Performance improvements were achieved using:

- U-Net++ architecture  
- ResNeSt backbone  
- Mixed precision training  
- Learning rate scheduling  
- Early stopping  

---

## Author

**Snigdha Talasila**  
VI Semester – IT  
AISEHack Phase-2 Submission
