# 🌾 A Unified Multi-Crop Digital Twin for Explainable AI-Driven Crop Monitoring and Intelligent Farm Management

<p align="center">
  <strong>Deep Learning | Explainable AI | Computer Vision | Digital Twin</strong>
</p>

## 1. Project Overview

Agriculture plays a significant role in food security and economic development. However, crop diseases negatively affect agricultural productivity, crop quality, and yield. Traditional disease identification methods primarily depend on manual inspection, which can be time-consuming and prone to human error.

This project proposes a unified multi-crop Digital Twin framework for intelligent crop monitoring and farm management. The implemented disease-diagnosis module uses deep learning and Explainable Artificial Intelligence (XAI) to identify paddy leaf diseases from images.

The system uses **EfficientNet-B0**, a convolutional neural network pretrained on ImageNet, and applies transfer learning to classify ten paddy leaf conditions. Grad-CAM is integrated to visualize the image regions influencing the model's predictions.

The current implementation establishes the disease-diagnosis component of a planned multi-crop Digital Twin system.

## 2. Research Highlights

- Fine-tuned EfficientNet-B0 for paddy disease classification.
- Dataset containing 10,407 images across 10 classes.
- Transfer learning using pretrained ImageNet weights.
- Achieved 95.49% testing accuracy.
- Macro-averaged F1-score of 0.95.
- Explainable predictions using Grad-CAM heatmaps.
- Proposed extension toward multi-crop Digital Twin-based farm management.

## 3. Problem Statement

Crop diseases are among the major challenges affecting agricultural production. Early identification is essential to prevent disease spread and reduce crop losses.

Existing approaches face several challenges:

- Manual identification requires agricultural expertise.
- Visual inspection can produce inconsistent results.
- Deep learning predictions may lack interpretability.
- Many disease-detection systems focus on individual crops.
- Integrating disease diagnosis into intelligent farm-management systems remains challenging.

This research addresses these challenges by developing an explainable deep learning-based disease-diagnosis module that can serve as a foundation for a unified multi-crop Digital Twin.

## 4. Research Objectives

1. Develop an automated paddy leaf disease classification system.
2. Implement EfficientNet-B0 using transfer learning.
3. Classify nine disease or damage conditions and one healthy condition.
4. Improve model interpretability using Grad-CAM.
5. Evaluate the model using standard classification metrics.
6. Establish a foundation for extending disease monitoring across multiple crops.

## 5. Proposed System

The proposed framework consists of an image-based disease-diagnosis pipeline.

The input leaf image undergoes preprocessing and is passed to the trained EfficientNet-B0 model. The model predicts the corresponding disease class and generates a confidence score.

Grad-CAM produces a visual heatmap to highlight the regions contributing to the prediction.

The diagnosis module is intended to become part of a larger Digital Twin framework that can incorporate crop information, environmental conditions, and intelligent farm-management recommendations in future development.

## 6. System Architecture

### Overall Workflow

```mermaid
flowchart TD
    A[Input Paddy Leaf Image] --> B[Image Preprocessing]
    B --> C[Resize 224 x 224]
    C --> D[Normalization]
    D --> E[EfficientNet-B0]
    E --> F[Feature Extraction]
    F --> G[Classification Layer]
    G --> H[Disease Prediction]
    G --> I[Softmax Confidence]
    F --> J[Grad-CAM]
    J --> K[Explainability Heatmap]
    H --> L[Diagnosis Output]
    I --> L
    K --> L
    L --> M[Planned Multi-Crop Digital Twin]
```

### Architecture Components

| Component | Description |
|---|---|
| Input Layer | Accepts paddy leaf images |
| Preprocessing | Resizing and normalization |
| Feature Extraction | EfficientNet-B0 backbone |
| Classification | Predicts one of ten classes |
| Confidence | Calculates prediction probability |
| Explainability | Grad-CAM visualization |
| Digital Twin | Planned multi-crop integration |

## 7. Dataset Description

The research uses the Paddy Disease Dataset available on Kaggle.

**Dataset Information**

| Parameter | Details |
|---|---|
| Dataset Name | Paddy Disease Dataset |
| Total Images | 10,407 |
| Number of Classes | 10 |
| Training Images | 8,325 |
| Testing Images | 2,082 |
| Train-Test Split | 80:20 |
| Random Seed | 42 |

### Disease Categories

| No. | Disease / Condition |
|---|---|
| 1 | Bacterial Leaf Blight |
| 2 | Bacterial Leaf Streak |
| 3 | Bacterial Panicle Blight |
| 4 | Blast |
| 5 | Brown Spot |
| 6 | Dead Heart |
| 7 | Downy Mildew |
| 8 | Hispa |
| 9 | Normal (Healthy) |
| 10 | Tungro |

Dataset source: [Paddy Disease Dataset – Kaggle](https://www.kaggle.com/datasets/bhuvan8903/paddy-disease-dataset)

## 8. Data Preprocessing

Image preprocessing is performed to maintain consistent input dimensions and improve model training.

**Preprocessing techniques:**

- Image resizing to 224 × 224 pixels.
- Conversion of images into tensors.
- ImageNet channel normalization.
- Horizontal flipping with probability 0.5.
- Random rotation up to 15 degrees.
- Reproducible dataset splitting using random seed 42.

Data augmentation is applied only to the training images. Testing images receive resizing and normalization without augmentation.

## 9. Deep Learning Model – EfficientNet-B0

EfficientNet-B0 is used as the primary classification architecture.

The model is pretrained on ImageNet and fine-tuned using the paddy disease dataset.

### Model Architecture

- Pretrained ImageNet backbone.
- Initial convolutional stem.
- Seven MBConv stages.
- Squeeze-and-Excitation modules.
- SiLU activation functions.
- Dropout layer.
- Modified fully connected classification layer.

The original 1000-class classification layer is replaced with a 10-class output layer.

**Model Parameters**

| Parameter | Value |
|---|---:|
| Architecture | EfficientNet-B0 |
| Total Parameters | 4,020,358 |
| Output Classes | 10 |
| Input Resolution | 224 × 224 |
| Trainable Parameters | 4,020,358 |

## 10. Training Configuration

| Parameter | Configuration |
|---|---|
| Framework | PyTorch |
| Model | EfficientNet-B0 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Batch Size | 32 |
| Epochs | 20 |
| Hardware | NVIDIA Tesla T4 GPU |
| CUDA Version | 12.8 |

## 11. Explainable AI – Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to interpret the predictions generated by the deep learning model.

It highlights the important image regions that influence the classification decision.

### Grad-CAM Workflow

1. Extract feature maps from the final convolutional feature block.
2. Calculate gradients for the predicted class.
3. Compute the importance weights of feature maps.
4. Apply ReLU to the weighted feature-map combination.
5. Resize the heatmap to the original image dimensions.
6. Overlay the heatmap on the input image.

### Benefits

- Improves model interpretability.
- Visualizes important leaf regions.
- Helps examine the model's prediction behaviour.
- Provides visual explanations alongside classification results.

## 12. Experimental Results

The model was trained for 20 epochs and evaluated on 2,082 held-out images.

### Overall Performance

| Evaluation Metric | Result |
|---|---:|
| Training Accuracy | 97.14% |
| Testing Accuracy | 95.49% |
| Training Loss | 0.0930 |
| Testing Loss | 0.1907 |
| Macro Precision | 0.95 |
| Macro Recall | 0.95 |
| Macro F1-Score | 0.95 |
| Weighted F1-Score | 0.96 |

### Per-Class Performance

| Disease Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Bacterial Leaf Blight | 0.97 | 0.95 | 0.96 |
| Bacterial Leaf Streak | 1.00 | 0.93 | 0.97 |
| Bacterial Panicle Blight | 0.90 | 1.00 | 0.95 |
| Blast | 0.95 | 0.95 | 0.95 |
| Brown Spot | 0.97 | 0.90 | 0.94 |
| Dead Heart | 1.00 | 0.97 | 0.98 |
| Downy Mildew | 0.86 | 0.93 | 0.90 |
| Hispa | 0.98 | 0.96 | 0.97 |
| Normal | 0.96 | 0.96 | 0.96 |
| Tungro | 0.90 | 0.97 | 0.93 |

## 13. Performance Evaluation

The model demonstrates promising classification performance across the ten paddy conditions.

Key observations:

- Testing accuracy reached 95.49%.
- Dead Heart achieved the highest F1-score of 0.98.
- Downy Mildew recorded the lowest F1-score of 0.90.
- The confusion matrix identifies misclassification patterns across disease categories.
- Grad-CAM provides qualitative visual explanations for predictions.

## 14. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Model Architecture | EfficientNet-B0 |
| Computer Vision | Torchvision |
| Explainable AI | Grad-CAM |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Model Evaluation | Scikit-learn |
| Dataset | Kaggle |
| Development Environment | Google Colab |
| Version Control | Git and GitHub |

## 15. Implementation Workflow

```mermaid
flowchart TD
    A[Collect Dataset] --> B[Load Dataset]
    B --> C[Preprocess Images]
    C --> D[Split Dataset]
    D --> E[Load Pretrained Model]
    E --> F[Fine-Tune EfficientNet-B0]
    F --> G[Evaluate Model]
    G --> H[Generate Confusion Matrix]
    G --> I[Generate Grad-CAM]
    H --> J[Analyse Results]
    I --> J
    J --> K[Save Model Weights]
    K --> L[Perform Image Prediction]
```

## 16. Limitations

The current research has certain limitations:

- Experiments use one example crop: paddy.
- Evaluation is based on one random 80:20 split.
- No independent external test dataset is available.
- The model requires additional evaluation using real-world field images.
- Grad-CAM explanations have been evaluated qualitatively rather than against annotated disease regions.
- The complete multi-crop Digital Twin framework is not yet implemented.

## 17. Future Enhancements

The following improvements are planned:

1. Extend the classification pipeline to multiple crop varieties.
2. Compare CNN architectures with Vision Transformers.
3. Explore multimodal Large Language Models for image-based agricultural analysis.
4. Integrate environmental and crop-related information.
5. Develop a unified multi-crop Digital Twin.
6. Introduce explainable recommendations for intelligent farm management.
7. Evaluate the model using independent field datasets.
8. Conduct repeated experiments using multiple random seeds.
9. Investigate class weighting and learning-rate scheduling.

## 18. Research Contributions

The major contributions of this work include:

- An EfficientNet-B0-based paddy disease classification model.
- A ten-class disease-diagnosis pipeline.
- Integration of Grad-CAM for explainable predictions.
- Detailed model architecture and parameter analysis.
- Experimental evaluation using classification metrics and a confusion matrix.
- A proposed foundation for a unified multi-crop Digital Twin.

## 19. Authors and Project Guide

**Project Authors**

- Dharshni V M
- Bhuvaneshwaran H
- Rakshitha J

**Department:** Artificial Intelligence and Machine Learning

**Institution:** Saveetha Engineering College, Chennai, Tamil Nadu, India.

**Project Guide:** S. Sathish Babu, Assistant Professor, Department of AIML.

## 20. Acknowledgement

We express our sincere gratitude to the Department of Artificial Intelligence and Machine Learning, Saveetha Engineering College, for providing the necessary support and guidance throughout this research work.

## 21. References

1. Petchiammal et al., "Paddy Doctor: A Visual Image Dataset for Automated Paddy Disease Classification and Benchmarking," CODS-COMAD, 2023.
2. Mohanty et al., "Using Deep Learning for Image-Based Plant Disease Detection," Frontiers in Plant Science, 2016.
3. Tan and Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," ICML, 2019.
4. Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization," ICCV, 2017.
5. Dosovitskiy et al., "An Image Is Worth 16×16 Words: Transformers for Image Recognition at Scale," ICLR, 2021.
6. Kingma and Ba, "Adam: A Method for Stochastic Optimization," ICLR, 2015.

---

<p align="center">
  <strong>🌱 Towards Explainable AI and Intelligent Digital Agriculture</strong>
</p>
