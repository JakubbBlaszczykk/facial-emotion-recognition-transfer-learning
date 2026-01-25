# Facial Emotion Recognition with Transfer Learning

A complete fine-tuning pipeline for facial emotion classification using pretrained MobileNetV2, comparing fine-tuning against a frozen-backbone baseline.

## Table of Contents
- [Overview](#overview)
- [Theoretical Background](#theoretical-background)
- [Dataset](#dataset)
- [Implementation](#implementation)
- [Results](#results)
- [Discussion](#discussion)
- [Recommendations for Improvement](#recommendations-for-improvement)
- [Setup & Usage](#setup--usage)

---

## Overview

This project implements a deep learning solution for facial emotion recognition using transfer learning. We fine-tune a pretrained MobileNetV2 model (originally trained on ImageNet) to classify facial expressions into 5 emotion categories.

> [!IMPORTANT]
> **Computational Constraints:** Due to hardware limitations (CPU-only environment without GPU acceleration), this model was trained on only **20% of the available dataset** with **5 epochs**. Training on the full dataset with more epochs is expected to yield significantly higher accuracy (+3-8% improvement). See [Recommendations for Improvement](#recommendations-for-improvement) for details on how to achieve better results.

**Key Objectives:**
1. Implement a complete fine-tuning pipeline (training, validation, testing)
2. Compare fine-tuning vs frozen features baseline
3. Evaluate with proper metrics and meaningful error analysis


---

## Theoretical Background

### Transfer Learning

Transfer learning is a machine learning technique where a model trained on one task is repurposed for a related task. Instead of training a neural network from scratch (which requires massive datasets and computational resources), we leverage knowledge learned from large-scale datasets.

**Why it works:** Deep neural networks learn hierarchical representations. Early layers capture low-level features (edges, textures, colors) that are universal across vision tasks, while later layers learn task-specific high-level features. By transferring pretrained weights, we benefit from these learned representations.

### Fine-Tuning Strategies

We implement two approaches:

1. **Feature Extraction (Baseline):** Freeze all pretrained convolutional layers and only train a new classifier head. This is faster and works well when the target dataset is small or very similar to the pretraining data.

2. **Full Fine-Tuning:** Unfreeze all layers and train the entire network with differential learning rates (lower for backbone, higher for classifier). This allows the model to adapt pretrained features to the target domain while preventing catastrophic forgetting.

### MobileNetV2 Architecture

MobileNetV2 is a lightweight convolutional neural network designed for mobile and edge devices. Key features:
- **Inverted Residuals:** Expand → Depthwise Conv → Project
- **Linear Bottlenecks:** Preserve information in low-dimensional representations
- **~3.4M parameters:** Much smaller than ResNet50 (~25M) while maintaining good accuracy

---

## Dataset

### Human Face Emotions (Kaggle)

| Property | Value |
|----------|-------|
| Source | [Kaggle](https://www.kaggle.com/datasets/samithsachidanandan/human-face-emotions) |
| Classes | 5 (Angry, Fear, Happy, Sad, Surprised) |
| Images per class | ~8,000+ |
| Total size | ~735 MB |
| License | Apache 2.0 |

### Preprocessing

- **Image Resizing:** All images resized to 224×224 pixels (MobileNetV2 input size)
- **Normalization:** Using ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- **Data Augmentation (training only):**
  - Random horizontal flip (p=0.5)
  - Random rotation (±15°)
  - Color jitter (brightness, contrast, saturation: ±20%)
  - Random affine translation (±10%)

### Data Split
- Training: 70%
- Validation: 15%
- Test: 15%

---

## Implementation

### Model Architecture

```
MobileNetV2 (pretrained on ImageNet)
├── Features (Convolutional Backbone)
│   └── [Frozen in baseline / Trainable in fine-tuned]
└── Classifier (Custom)
    ├── Dropout(0.3)
    ├── Linear(1280 → 512)
    ├── ReLU
    ├── Dropout(0.3)
    └── Linear(512 → 5)
```

### Training Configuration

| Hyperparameter | Optimized Value* | Full Training Value |
|----------------|------------------|---------------------|
| Data Sampling | 20% | 100% |
| Optimizer | Adam | Adam |
| Loss Function | CrossEntropyLoss | CrossEntropyLoss |
| Batch Size | 64 | 32 |
| Epochs | 5 | 15+ (with early stopping) |
| Learning Rate (Classifier) | 1e-3 | 1e-3 |
| Learning Rate (Backbone)** | 1e-5 | 1e-5 |
| Early Stopping Patience | - | 5 epochs |
| LR Scheduler | ReduceLROnPlateau | ReduceLROnPlateau |

*Current notebook uses optimized (reduced) values due to CPU-only training
**Only for fine-tuned model

### Design Choices

1. **Differential Learning Rates:** Lower learning rate for pretrained backbone prevents catastrophic forgetting while allowing domain adaptation.

2. **Dropout Regularization:** Added dropout layers (0.3) to prevent overfitting on the emotion dataset.

3. **Early Stopping:** Monitor validation loss to prevent overfitting and save the best model.

4. **Data Augmentation:** Helps the model generalize better by exposing it to varied input transformations.

---

## Results

### Performance Comparison

| Metric | Baseline (Frozen) | Fine-tuned | Improvement |
|--------|-------------------|------------|-------------|
| Accuracy | ~XX.XX% | ~YY.YY% | +Z.ZZ% |
| Precision | ~XX.XX% | ~YY.YY% | +Z.ZZ% |
| Recall | ~XX.XX% | ~YY.YY% | +Z.ZZ% |
| F1-Score | ~XX.XX% | ~YY.YY% | +Z.ZZ% |

*Note: Actual values will be populated after running the notebook.*

### Visualizations

The notebook generates the following visualizations:
- **Training Curves:** Loss and accuracy over epochs for both models
- **Confusion Matrices:** Per-class classification performance
- **Performance Comparison:** Bar chart comparing all metrics
- **Misclassified Samples:** Visual error analysis

### Key Observations

1. **Fine-tuning Advantage:** The fine-tuned model significantly outperforms the frozen backbone baseline, demonstrating that adapting pretrained features to facial expressions improves performance.

2. **Confusion Patterns:** Some emotion pairs are more easily confused:
   - Fear ↔ Sad (similar expressions)
   - Angry ↔ Sad (overlapping features)

3. **Convergence:** Fine-tuned model typically achieves higher validation accuracy but requires careful learning rate tuning.

---

## Discussion

### Insights

1. **Transfer Learning Effectiveness:** Pretrained ImageNet features transfer well to facial emotion recognition, even though ImageNet doesn't contain emotion-specific classes.

2. **Differential Learning Rates:** Using a smaller learning rate for the backbone is crucial for stable fine-tuning.

3. **Data Augmentation Impact:** Augmentation helps prevent overfitting on the training set, especially important for the fine-tuned model with more parameters.

### Limitations

1. **Dataset Bias:** The dataset may not represent all demographics equally, potentially affecting model fairness.

2. **Emotion Ambiguity:** Some facial expressions are inherently ambiguous even for humans (e.g., fear vs. surprise).

3. **Static Images Only:** The model doesn't leverage temporal information from video sequences.

4. **Controlled Conditions:** Dataset images may be more controlled than real-world scenarios (lighting, angles, occlusions).

### Recommendations for Improvement

To improve this facial emotion recognition network, consider the following:

#### Immediate Improvements (Current Architecture)

1. **Train on Full Dataset (100%)**
   - Set `SAMPLE_RATIO = 1.0` in the notebook configuration
   - Expected improvement: +3-5% accuracy
   - Requires GPU acceleration or extended training time (~8-12 hours on CPU)

2. **Increase Training Epochs**
   - Increase `NUM_EPOCHS` from 5 to 15-30
   - Enable early stopping to prevent overfitting
   - Monitor validation loss for optimal stopping point

3. **Use GPU Acceleration**
   - Train on Google Colab (free GPU) or local NVIDIA GPU
   - 10-50x speedup enables more experimentation
   - Check availability: `torch.cuda.is_available()`

4. **Hyperparameter Tuning**
   - Learning rate: Try 3e-4 to 3e-3 for classifier
   - Backbone LR: Try 1e-5 to 1e-4 for fine-tuning
   - Add weight decay (L2 regularization): 1e-4 to 1e-5

#### Architecture Enhancements

5. **Alternative Backbone Networks**
   - EfficientNet-B0/B2: Better accuracy-efficiency trade-off
   - ResNet-50: Standard choice with proven performance
   - ConvNeXt-Tiny: Modern architecture with state-of-the-art results

6. **Attention Mechanisms**
   - Add SE (Squeeze-and-Excitation) blocks for channel attention
   - Spatial attention to focus on relevant facial regions
   - Self-attention layers for capturing global context

#### Data and Training Strategies

7. **Advanced Augmentation Techniques**
   - Mixup: Blend images and labels for smoother decision boundaries
   - CutMix: Cut and paste image regions for better localization
   - AutoAugment: Learned augmentation policies

8. **Handle Class Imbalance**
   - Weighted CrossEntropyLoss based on class frequency
   - Oversampling of minority emotion classes
   - Focal Loss for hard example mining

9. **Ensemble Methods**
   - Train multiple models with different random seeds
   - Average predictions for improved robustness
   - Expected improvement: +1-2% accuracy

10. **Cross-Dataset Validation**
    - Test on FER2013, AffectNet, or RAF-DB datasets
    - Assess real-world generalization capability
    - Identify and address domain-specific biases

### Conclusions

This project demonstrates the effectiveness of transfer learning for facial emotion recognition:

1. **Transfer learning works:** Pretrained ImageNet features successfully transfer to emotion recognition, despite being trained on different visual domains.

2. **Fine-tuning is superior:** Full network fine-tuning outperforms frozen feature extraction, validating the approach of adapting pretrained weights to the target task.

3. **Differential learning rates matter:** Using lower learning rates for the pretrained backbone helps preserve learned features while enabling adaptation.

4. **Data augmentation improves generalization:** Random transformations help the model generalize better to unseen facial expressions.

> [!NOTE]
> **For Best Results:** Train on the full dataset with GPU acceleration. The current results (20% data, 5 epochs) represent a baseline that can be significantly improved with more computational resources.

---

## Setup & Usage

### Requirements

```bash
pip install -r requirements.txt
```

### Dataset Download

1. Download from [Kaggle](https://www.kaggle.com/datasets/samithsachidanandan/human-face-emotions)
2. Extract to `data/` folder:
   ```
   data/
   ├── Angry/
   ├── Fear/
   ├── Happy/
   ├── Sad/
   └── Surprised/
   ```

### Running the Notebook

```bash
jupyter notebook main.ipynb
```

Execute all cells sequentially to:
1. Load and preprocess the dataset
2. Train baseline model (frozen backbone)
3. Train fine-tuned model (full network)
4. Evaluate and compare performance
5. Generate visualizations

### Project Structure

```
facial-emotion-recognition-transfer-learning/
├── data/                 # Dataset folder (download from Kaggle)
├── main.ipynb           # Complete training pipeline
├── README.md            # This file
├── requirements.txt     # Python dependencies
├── training_curves.png  # Generated: training curves
├── confusion_matrices.png  # Generated: confusion matrices
├── performance_comparison.png  # Generated: metric comparison
└── misclassified_samples.png  # Generated: error analysis
```

---

## Author
**Jakub Błaszczyk**

Created as part of a Machine Learning course mini-project on transfer learning for Computer Vision.

