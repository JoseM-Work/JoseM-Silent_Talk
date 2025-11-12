# Sign Language Recognition - Performance Metrics Report

**Generated:** October 24, 2025  
**Model:** action_recognition_model.keras  
**Test Samples:** 74  
**Training Samples:** 1,406  
**Total Classes:** 37 (A-Z, 0-9, Hello, SPACE)

---

## 📊 Overall Performance Summary

| Metric | Score |
|--------|-------|
| **Overall Accuracy** | **79.73%** |
| Precision (Macro) | 71.08% |
| Recall (Macro) | 73.19% |
| F1-Score (Macro) | 70.35% |
| Precision (Weighted) | 82.21% |
| Recall (Weighted) | 79.73% |
| F1-Score (Weighted) | 79.26% |
| Micro-average AUC | 98.88% |

### Performance Assessment
⚠️ **MODERATE**: Model shows moderate performance (70-80% accuracy range)

---

## 📈 Generated Visualizations

### 1. **confusion_matrix.png**
Full confusion matrix showing prediction counts across all classes. This visualization helps identify which gestures the model confuses with each other.

### 2. **confusion_matrix_normalized.png**
Normalized confusion matrix showing proportions (0-1 scale). Easier to identify confusion patterns across classes with different sample sizes.

### 3. **per_class_metrics.png**
Four-panel visualization showing:
- Precision per class
- Recall per class  
- F1-Score per class
- Support (sample count) per class

### 4. **roc_curves.png**
ROC curves for the first 10 classes with AUC scores, showing the model's classification performance.

### 5. **auc_distribution.png**
Bar chart showing AUC scores across all classes, with mean AUC baseline.

### 6. **performance_dashboard.png**
Comprehensive dashboard with:
- Overall metrics summary
- Top 5 best performing classes
- Bottom 5 worst performing classes
- Metrics comparison chart
- Test set class distribution

---

## 🎯 Best & Worst Performing Classes

### ✅ Top Performing (F1 = 1.00)
- **3, 4, 6, 8, 9, A, E, K, L, Q, S, X, Y, Z** - Perfect classification

### ⚠️ Moderate Performing (F1 = 0.70-0.90)
- **7** (F1: 0.857) - 75% precision, 100% recall
- **G** (F1: 0.857) - 75% precision, 100% recall
- **N** (F1: 0.889) - 100% precision, 80% recall
- **B, O, P** (F1: 0.80) - Various precision/recall combinations

### ❌ Poor Performing (F1 < 0.70)
- **Hello** (F1: 0.333) - 25% precision, 50% recall - *NEEDS ATTENTION*
- **1, 5, C, R, SPACE, V** (F1: 0.00) - No correct predictions - *CRITICAL*
- **2, F, H, J, U** (F1: 0.667) - 50-100% recall but variable precision
- **W** (F1: 0.50) - 50% precision, 50% recall

---

## 🔍 Key Confusion Patterns

Classes that are frequently misclassified (>20% confusion rate):

| True Gesture | Often Predicted As | Confusion Rate |
|--------------|-------------------|----------------|
| 5 | Hello | 100% |
| R | H | 100% |
| SPACE | Hello | 100% |
| C | O / U | 50% each |
| F | T | 50% |
| Hello | V | 50% |
| W | 7 | 50% |
| B | W | 33.3% |
| P | J | 33.3% |

**Analysis:**
- Similar hand shapes cause confusion (C↔O, R↔H, W↔7)
- "Hello" gesture has high confusion with multiple classes
- Static gestures (SPACE, numbers) need more distinct features

---

## 📉 Performance Distribution

- **Classes with F1 > 0.90:** 14 classes (41.2%) ✅
- **Classes with F1 0.70-0.90:** 7 classes (20.6%) ⚠️
- **Classes with F1 < 0.70:** 13 classes (38.2%) ❌

---

## 💡 Recommendations for Improvement

### 1. **Data Collection**
- Collect more training samples for classes with 0% F1-score (1, 5, C, R, SPACE, V)
- Current test set is small (74 samples) - increase test data for better evaluation
- Focus on "Hello" gesture - currently worst performing non-zero class

### 2. **Feature Engineering**
- Consider temporal features to better distinguish similar static gestures
- Add hand orientation features to distinguish C vs O, B vs W
- Implement hand tracking consistency checks for SPACE gesture

### 3. **Model Architecture**
- Current LSTM architecture achieves 79.73% - consider:
  - Adding attention mechanisms
  - Increasing sequence diversity in training
  - Implementing data augmentation (rotation, scaling, translation)

### 4. **Class Balancing**
- Some classes have very few test samples (0-1 samples)
- Implement stratified sampling to ensure all classes are well-represented
- Consider oversampling minority classes or SMOTE

### 5. **Confusion Reduction**
- Create gesture guidelines to make similar gestures more distinct
- Add multi-frame validation for stable predictions
- Implement confidence thresholding (current: 0.8 in predict.py)

---

## 📁 Files in This Directory

| File | Description |
|------|-------------|
| `classification_report.txt` | Detailed precision, recall, F1-score for each class |
| `confusion_matrix.png` | Raw count confusion matrix visualization |
| `confusion_matrix_normalized.png` | Proportional confusion matrix (0-1 scale) |
| `per_class_metrics.png` | Four-panel metrics visualization |
| `roc_curves.png` | ROC curves for first 10 classes |
| `auc_distribution.png` | AUC score distribution across classes |
| `performance_dashboard.png` | Comprehensive performance overview |
| `insights.txt` | Auto-generated key insights and findings |
| `metrics.json` | Machine-readable complete metrics data |
| `per_class_metrics.csv` | Exportable metrics table (Excel/spreadsheet compatible) |
| `README.md` | This comprehensive report |

---

## 🔄 How to Regenerate Metrics

To regenerate these performance metrics after model retraining:

```bash
python evaluate_model.py
```

This will:
1. Load the trained model from `models/action_recognition_model.keras`
2. Evaluate on the test set (5% of total data)
3. Generate all visualizations and reports
4. Save to `performance_metrics/` directory

---

## 📊 Using the Data

### For Analysis
- Open `metrics.json` for programmatic access
- Open `per_class_metrics.csv` in Excel/Google Sheets for sorting and filtering

### For Presentations
- Use PNG visualizations directly in reports/presentations
- Reference `classification_report.txt` for detailed numerical results
- Cite overall accuracy: **79.73%**

### For Model Improvement
- Focus on classes listed in "Poor Performing" section
- Review confusion patterns to understand model limitations
- Use insights to guide data collection and feature engineering

---

## ⚙️ Technical Details

- **Framework:** TensorFlow/Keras
- **Architecture:** LSTM (128→64 units)
- **Input:** 30-frame sequences of 126 hand landmarks (21 per hand × 3 coordinates × 2 hands)
- **Output:** 37 classes (softmax activation)
- **Loss:** Categorical crossentropy
- **Optimizer:** Adam
- **Training Epochs:** 200
- **Test Split:** 5% (random_state=42)

---

**For questions or issues, refer to the main project documentation.**
