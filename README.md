# low-light-enhancement
# Advanced ISP Pipeline for Low-Light Image Enhancement

## Overview

This project presents a novel **training-free Image Signal Processing (ISP) pipeline** for enhancing low-light images. Unlike deep learning approaches, this method requires **no training dataset, GPU, or pretrained models** while producing high-quality enhanced images through adaptive image processing techniques.

The proposed pipeline introduces a **Composite Noise Model** and **Cross-Stage Spatial Propagation**, allowing multiple ISP stages to share edge and noise information for consistent enhancement.

---

## Features

- Training-free image enhancement
- Nine-stage adaptive ISP pipeline
- Composite Noise Model
- Edge-guided adaptive denoising
- Guided Image Filter
- Laplacian Pyramid Detail Enhancement
- Adaptive White Balance
- Noise-aware CLAHE
- Adaptive Gamma Correction
- Edge-aware Sharpening
- O(N) Computational Complexity
- Python Implementation

---

## Proposed Pipeline

Input Image

↓

Stage 1 – Normalization

↓

Stage 2 – White Balance

↓

Stage 3 – Adaptive Exposure Boost

↓

Stage 4 – Edge-Guided Adaptive Denoising

↓

Stage 5 – Multi-scale Detail Enhancement

↓

Stage 6 – White Balance Refinement

↓

Stage 7 – Adaptive CLAHE Tone Mapping

↓

Stage 8 – Gamma Encoding

↓

Stage 9 – Edge-aware Sharpening

↓

Enhanced Image

---

## Novel Contributions

### Composite Noise Model

The proposed algorithm combines

- Physics-based Shot-Read Noise
- Local Spatial Noise Variance

to estimate an adaptive per-pixel noise map.

```
N(x,y)=0.5Nphys+0.5Nloc
```

---

### Cross-Stage Spatial Propagation

The edge map **E(x,y)** and composite noise map **N(x,y)** are computed only once during Stage 4 and reused in later stages for

- Detail Enhancement
- CLAHE
- Sharpening

This provides consistent spatial information across the complete pipeline.

---

## Technologies Used

- Python
- OpenCV
- NumPy
- SciPy
- scikit-image
- Matplotlib
- ReportLab

---

## Dataset

LOL (Low-Light) Dataset

Contains paired low-light and normal-light images captured in real indoor and outdoor environments.

---

## Evaluation Metrics

- Shannon Entropy
- Brightness Gain
- NIQE
- Color Naturalness Index (CNI)
- PSNR
- SSIM
- LOE

---

## Results

The proposed method achieved

- Higher Shannon Entropy
- Better Brightness Gain
- Improved NIQE
- Better structural preservation

while requiring no deep learning model or GPU.

---

## Advantages

✔ Training Free

✔ No GPU Required

✔ Fully Explainable

✔ Lightweight

✔ Real-time Capable

✔ Adaptive to Different Lighting Conditions

---

## Project Structure

```
Advanced-ISP-Pipeline/
│
├── dataset/
│
├── input/
│
├── output/
│
├── results/
│
├── figures/
│
├── reports/
│
├── src/
│   ├── stage1_normalization.py
│   ├── stage2_white_balance.py
│   ├── stage3_exposure_boost.py
│   ├── stage4_denoising.py
│   ├── stage5_detail_enhancement.py
│   ├── stage6_white_balance_refinement.py
│   ├── stage7_clahe.py
│   ├── stage8_gamma.py
│   ├── stage9_sharpen.py
│   └── utils.py
│
├── main.py
│
├── requirements.txt
│
└── README.md
```

---

## Future Improvements

- RAW image support
- Embedded ARM implementation
- Video enhancement
- Learned noise coefficient estimation
- Real-time optimization
- HDR image enhancement

---

## Citation

If you use this project in your research, please cite:

A Spatially Adaptive Edge-Guided ISP Pipeline for Low-Light Image Enhancement.

---

## License

This project is released for academic and educational purposes.# Advanced ISP Pipeline for Low-Light Image Enhancement

## Overview

This project presents a novel **training-free Image Signal Processing (ISP) pipeline** for enhancing low-light images. Unlike deep learning approaches, this method requires **no training dataset, GPU, or pretrained models** while producing high-quality enhanced images through adaptive image processing techniques.

The proposed pipeline introduces a **Composite Noise Model** and **Cross-Stage Spatial Propagation**, allowing multiple ISP stages to share edge and noise information for consistent enhancement.

---

## Features

- Training-free image enhancement
- Nine-stage adaptive ISP pipeline
- Composite Noise Model
- Edge-guided adaptive denoising
- Guided Image Filter
- Laplacian Pyramid Detail Enhancement
- Adaptive White Balance
- Noise-aware CLAHE
- Adaptive Gamma Correction
- Edge-aware Sharpening
- O(N) Computational Complexity
- Python Implementation

---

## Proposed Pipeline

Input Image

↓

Stage 1 – Normalization

↓

Stage 2 – White Balance

↓

Stage 3 – Adaptive Exposure Boost

↓

Stage 4 – Edge-Guided Adaptive Denoising

↓

Stage 5 – Multi-scale Detail Enhancement

↓

Stage 6 – White Balance Refinement

↓

Stage 7 – Adaptive CLAHE Tone Mapping

↓

Stage 8 – Gamma Encoding

↓

Stage 9 – Edge-aware Sharpening

↓

Enhanced Image

---

## Novel Contributions

### Composite Noise Model

The proposed algorithm combines

- Physics-based Shot-Read Noise
- Local Spatial Noise Variance

to estimate an adaptive per-pixel noise map.

```
N(x,y)=0.5Nphys+0.5Nloc
```

---

### Cross-Stage Spatial Propagation

The edge map **E(x,y)** and composite noise map **N(x,y)** are computed only once during Stage 4 and reused in later stages for

- Detail Enhancement
- CLAHE
- Sharpening

This provides consistent spatial information across the complete pipeline.

---

## Technologies Used

- Python
- OpenCV
- NumPy
- SciPy
- scikit-image
- Matplotlib
- ReportLab

---

## Dataset

LOL (Low-Light) Dataset

Contains paired low-light and normal-light images captured in real indoor and outdoor environments.

---

## Evaluation Metrics

- Shannon Entropy
- Brightness Gain
- NIQE
- Color Naturalness Index (CNI)
- PSNR
- SSIM
- LOE

---

## Results

The proposed method achieved

- Higher Shannon Entropy
- Better Brightness Gain
- Improved NIQE
- Better structural preservation

while requiring no deep learning model or GPU.

---

## Advantages

✔ Training Free

✔ No GPU Required

✔ Fully Explainable

✔ Lightweight

✔ Real-time Capable

✔ Adaptive to Different Lighting Conditions

---

## Project Structure

```
Advanced-ISP-Pipeline/
│
├── dataset/
│
├── input/
│
├── output/
│
├── results/
│
├── figures/
│
├── reports/
│
├── src/
│   ├── stage1_normalization.py
│   ├── stage2_white_balance.py
│   ├── stage3_exposure_boost.py
│   ├── stage4_denoising.py
│   ├── stage5_detail_enhancement.py
│   ├── stage6_white_balance_refinement.py
│   ├── stage7_clahe.py
│   ├── stage8_gamma.py
│   ├── stage9_sharpen.py
│   └── utils.py
│
├── main.py
│
├── requirements.txt
│
└── README.md
```

---

## Future Improvements

- RAW image support
- Embedded ARM implementation
- Video enhancement
- Learned noise coefficient estimation
- Real-time optimization
- HDR image enhancement

---

## Citation

If you use this project in your research, please cite:

A Spatially Adaptive Edge-Guided ISP Pipeline for Low-Light Image Enhancement.

---

## License

This project is released for academic and educational purposes.
