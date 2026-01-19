# CIFAR-100 Image Classifier

**Author: Wojciech Jurewicz**

**A project for the "Machine Learning" course at the Technical University of Lodz.**

---

This project implements a comprehensive deep learning pipeline for classifying images from the CIFAR-100 dataset using transfer learning with ResNet-18. The project explores two distinct training approaches: training only the final classification layer (frozen feature extractor) and fine-tuning the entire pretrained network.
## Key Features

- **Transfer Learning with ResNet-18**: Leverages a pretrained ResNet-18 model, reducing training time and improving performance on the relatively small CIFAR-100 dataset.
- **Two Training Strategies**: Compares frozen feature extraction (training only the final layer) versus full fine-tuning (training all layers).
- **Comprehensive EDA**: The `eda.ipynb` and `preprocessing.ipynb` notebooks provide thorough analysis of the CIFAR-100 dataset, exploring class distribution, superclass groupings, and image characteristics.
- **GPU Acceleration**: Utilizes CUDA for efficient training on GPU hardware with optimized DataLoader settings.
- **Robust Evaluation**: Extensive model evaluation including confusion matrices, per-class accuracy, superclass analysis, and misclassification visualization.
- **Data Augmentation**: Implements various augmentation techniques including random flips, crops, and color jittering to improve model generalization.


## Data

The CIFAR-100 dataset consists of 60,000 32×32 color images in 100 classes, with 600 images per class. The 100 classes are grouped into 20 superclasses. There are 50,000 training images and 10,000 test images.

## Workflow

### 1. Data Preprocessing (`preprocessing.ipynb`)
- Computes dataset statistics (mean, std) for normalization
- Saves preprocessing configuration for consistent transforms across notebooks
- Creates train/test data loaders with augmentation

### 2. Exploratory Data Analysis (`eda.ipynb`)
- Visualizes sample images from each class
- Analyzes class distribution and dataset imbalance
- Explores superclass groupings
- Generates statistical summaries

### 3. Frozen Model Training (`model_frozen.ipynb`)
- Loads pretrained ResNet-18 with frozen convolutional layers
- Trains only the final fully-connected layer
- Uses GPU acceleration (CUDA)
- Saves training history and model checkpoints

### 4. Fine-tuned Model Training (`model_finetuned.ipynb`)
- Fine-tunes all layers of pretrained ResNet-18
- Uses lower learning rate for better convergence
- Implements learning rate scheduling
- Trains for more epochs to leverage full model capacity
- Saves checkpoints and training curves

### 5. Model Evaluation (`evaluation.ipynb`)
- Loads both trained models
- Compares performance metrics (accuracy, loss)
- Generates confusion matrices
- Analyzes per-class and per-superclass accuracy
- Visualizes misclassified samples
- Creates comprehensive comparison plots

## Modeling and Results

Two models were trained and evaluated with the following results:

| Model | Accuracy | Top-5 Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
|-------|----------|----------------|-------------------|----------------|------------------|
| Frozen ResNet-18 | 54.90% | 83.17% | 58.02% | 54.90% | 53.77% |
| Fine-tuned ResNet-18 | 76.77% | 93.30% | 77.70% | 76.77% | 76.98% |

The Fine-tuned model shows significant improvements across all metrics compared to the Frozen model:
- **+21.87%** improvement in accuracy
- **+10.13%** improvement in top-5 accuracy  
- **+19.68%** improvement in precision
- **+23.22%** improvement in F1-score

### Training Configuration

**Frozen Model:**
- Architecture: ResNet-18 with frozen feature extraction layers
- Final layer: Fully connected layer with dropout (0.5)
- Parameters trained: ~425K (FC layer only)
- Optimizer: Adam
- Learning rate: 0.001
- Batch size: 64
- Epochs: 25
- Best validation accuracy: 55.54%

**Fine-tuned Model:**
- Architecture: ResNet-18 with all layers trainable
- Final layers: FC (512→256) + ReLU + Dropout (0.3) + FC (256→100)
- Parameters trained: ~11.2M (all layers)
- Optimizer: Adam  
- Learning rate: 0.0001
- Batch size: 64
- Epochs: 40
- Best validation accuracy: 76.70%

### Data Augmentation
Both models used data augmentation pipeline:
- Random horizontal flips
- Random crops (padding=4)
- ColorJitter (brightness, contrast, saturation)
- Normalization using ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

### Key Findings

**Superclass-Level Performance:**
- Frozen model: 67.97% accuracy at superclass level
- Fine-tuned model: 85.70% accuracy at superclass level

**Best Performing Classes (Fine-tuned):**
Top 5 classes with highest accuracy:
1. Skunk - 95.0%
2. Motorcycle - 95.0%  
3. Wardrobe - 94.0%
4. Tractor - 92.0%
5. Apple - 92.0%

**Most Challenging Classes (Fine-tuned):**
Bottom 5 classes with lowest accuracy:
1. Shark - 54.0%
2. Boy - 56.0%
3. Otter - 56.0%
4. Girl - 57.0%
5. Seal - 57.0%

**Most Confused Pairs:**
The model most frequently confuses:
- Oak tree ↔ Maple tree (20 & 19 misclassifications)
- Girl ↔ Woman/Boy (17 & 16 misclassifications)
- Dolphin → Plain (18 misclassifications)

Detailed results and visualizations are available in `evaluation.ipynb`
