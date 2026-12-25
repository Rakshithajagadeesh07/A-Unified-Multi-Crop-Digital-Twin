# A Unified Multi-Crop Digital Twin for Explainable AI-Driven Crop Monitoring and Intelligent Farm Management

## Project Overview

Crop diseases significantly affect agricultural productivity and crop quality. Early identification of diseases is essential for effective crop management.

This project presents an AI-driven crop disease detection system using deep learning and Explainable AI (XAI). It uses **EfficientNet-B0** with transfer learning to classify paddy leaf diseases and **Grad-CAM** to visualize the regions influencing model predictions.

The disease-diagnosis module is the first component of a planned multi-crop Digital Twin for intelligent farm management.

## Objectives

- Detect paddy leaf diseases using deep learning.
- Classify leaf images into different disease categories.
- Apply transfer learning using EfficientNet-B0.
- Improve prediction transparency using Grad-CAM.
- Establish a foundation for a multi-crop Digital Twin system.

## Technologies Used

- Python
- PyTorch
- EfficientNet-B0
- Deep Learning
- Computer Vision
- Grad-CAM
- NumPy
- Matplotlib
- Scikit-learn

## Dataset

The project uses a Kaggle Paddy Disease Dataset containing:

- Total images: 10,407
- Number of classes: 10
- Training images: 8,325
- Testing images: 2,082

### Disease Classes

1. Bacterial Leaf Blight
2. Bacterial Leaf Streak
3. Bacterial Panicle Blight
4. Blast
5. Brown Spot
6. Dead Heart
7. Downy Mildew
8. Hispa
9. Normal (Healthy)
10. Tungro

## Model Architecture

The project uses EfficientNet-B0 pretrained on ImageNet.

Key implementation details:

- Input image size: 224 × 224
- Optimizer: Adam
- Learning rate: 0.001
- Loss function: Cross Entropy Loss
- Training epochs: 20
- Output classes: 10

## Results

| Metric | Result |
|---|---:|
| Training Accuracy | 97.14% |
| Testing Accuracy | 95.49% |
| Macro Precision | 0.95 |
| Macro Recall | 0.95 |
| Macro F1-Score | 0.95 |

## Explainable AI – Grad-CAM

Grad-CAM is used to generate heatmaps highlighting the image regions that influence the model's predictions. This helps make the disease classification process more interpretable.

## Future Enhancements

- Extend disease detection to multiple crop varieties.
- Compare CNN models with Vision Transformers.
- Explore multimodal Large Language Models.
- Integrate environmental and crop-related data.
- Develop a Digital Twin for intelligent farm monitoring.
- Provide explainable recommendations for farm management.

## Project Team

- Rakshitha J
- Dharshni V M
- Bhuvaneshwaran H


**Department:** Artificial Intelligence and Machine Learning  
**Institution:** Saveetha Engineering College, Chennai

## Acknowledgment

We thank the Department of Artificial Intelligence and Machine Learning, Saveetha Engineering College, for their support and guidance.
