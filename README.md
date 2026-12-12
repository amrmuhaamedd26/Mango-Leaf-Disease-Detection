# Mango Leaf Disease Detection

## Project Overview
A deep learning image classification system for detecting mango leaf diseases using three CNN models.

## Dataset
- Dataset: Mango Leaf Disease Dataset
- Total images: 4,000
- Number of classes: 8
- Training images: 2,800
- Validation images: 601
- Testing images: 599

Dataset link:
https://www.kaggle.com/datasets/aryashah2k/mango-leaf-disease-dataset

## Disease Classes
- Anthracnose
- Bacterial Canker
- Cutting Weevil
- Die Back
- Gall Midge
- Healthy
- Powdery Mildew
- Sooty Mould

## Models
1. Baseline CNN
2. Paper CNN
3. EfficientNetB0 (Transfer Learning)

## Reference Paper
Comparative Analysis of Deep Learning Models for Crop
Disease Detection: A Transfer Learning Approach.

## Preprocessing
- RGB image conversion
- Image resizing to 150 x 150
- Model-specific normalization
- Data augmentation
- Group-aware dataset splitting
- Fixed random seed: 42

## Experimental Results

| Model | Test Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Baseline CNN | 95.49% | 95.53% | 95.50% | 95.43% |
| Paper CNN | 98.00% | 98.01% | 98.00% | 97.99% |
| EfficientNetB0 | 98.66% | 98.67% | 98.67% | 98.66% |

## Project Structure

    Mango_Project/
    ├── dataset/
    ├── splits/
    ├── saved_models/
    ├── results/
    ├── data_exploration.py
    ├── data_splitting.py
    ├── data_preprocessing.py
    ├── baseline.py
    ├── paper_model.py
    ├── efficientnet_model.py
    ├── train.py
    ├── evaluate.py
    ├── app.py
    ├── requirements.txt
    └── README.md

## Installation

    pip install -r requirements.txt

## Data Preparation

Download and extract the dataset into the dataset directory.

    python data_exploration.py
    python data_splitting.py
    python data_preprocessing.py

## Model Training

    python train.py --model baseline --epochs 30
    python train.py --model paper_cnn --epochs 30
    python train.py --model efficientnet --epochs 15

## Model Evaluation

    python evaluate.py

## Demo Application

    python app.py

Open http://127.0.0.1:7860 in your browser.

The application provides:
- Disease prediction
- Class probabilities
- Model comparison
- Confusion matrices
- Classification reports
- Training performance analysis

## Technologies
Python, TensorFlow, Keras, NumPy, Pandas,
Scikit-learn, Matplotlib, Seaborn and Gradio.

## Hardware
- NVIDIA GeForce RTX 3050
- TensorFlow 2.16.1
- Ubuntu 22.04 (WSL2)

## Limitations
The models classify images into eight predefined classes.
Performance on unseen real-world images may vary.
The results are not a substitute for expert diagnosis.

## Conclusion
EfficientNetB0 achieved the highest test accuracy,
while Baseline CNN achieved the fastest measured inference.
