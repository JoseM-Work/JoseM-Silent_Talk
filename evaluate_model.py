"""
Performance Metrics and Visualization Script
This script evaluates the trained sign language recognition model and generates:
- Confusion Matrix
- Classification Report (Accuracy, Precision, Recall, F1-Score)
- ROC Curves and AUC Scores
- Per-class Performance Metrics
- Visualizations and Insights
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, 
    classification_report, 
    accuracy_score,
    precision_recall_fscore_support,
    roc_curve,
    auc,
    roc_auc_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import pandas as pd
from itertools import cycle

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

# Suppress matplotlib warnings
import warnings
warnings.filterwarnings('ignore')
import sys
sys.stdout.flush()

# --- Configuration ---
DATA_PATH = os.path.join('MP_Data_Landmarks')
MODEL_PATH = os.path.join('models', 'action_recognition_model.keras')
SEQUENCE_LENGTH = 30
OUTPUT_DIR = 'performance_metrics'

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("="*80)
print("SIGN LANGUAGE RECOGNITION MODEL - PERFORMANCE EVALUATION")
print("="*80)
print(f"\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"Model Path: {MODEL_PATH}")
print(f"Data Path: {DATA_PATH}")
print(f"Output Directory: {OUTPUT_DIR}")

# --- Load Model ---
print("\n[1/7] Loading trained model...")
if not os.path.exists(MODEL_PATH):
    print(f"Error: Model file not found at '{MODEL_PATH}'.")
    exit()

try:
    model = load_model(MODEL_PATH, compile=False)
    # Recompile with current environment settings
    model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
    print(f"✓ Model loaded successfully!")
    print(f"  Model architecture:")
    # model.summary()  # Skip for cleaner output
    sys.stdout.flush()
except Exception as e:
    print(f"✗ Error loading model: {e}")
    exit()

# --- Load Data ---
print("\n[2/7] Loading dataset...")
actions = np.array(sorted(os.listdir(DATA_PATH)))
print(f"  Detected {len(actions)} action classes: {', '.join(actions[:10])}...")

label_map = {label: num for num, label in enumerate(actions)}

sequences, labels = [], []

for idx, action in enumerate(actions):
    if idx % 5 == 0:
        print(f"  Loading action {idx+1}/{len(actions)}: {action}")
        sys.stdout.flush()
    action_path = os.path.join(DATA_PATH, action)
    seq_folders = [f for f in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, f))]
    
    for seq_folder in seq_folders:
        seq_path = os.path.join(action_path, seq_folder)
        try:
            frame_files = sorted([f for f in os.listdir(seq_path) if f.endswith('.npy')],
                               key=lambda x: int(os.path.splitext(x)[0]))
            
            frames = []
            for frame_file in frame_files:
                frame_path = os.path.join(seq_path, frame_file)
                frame_data = np.load(frame_path)
                frames.append(frame_data)
            
            sequence = np.array(frames)
            
            if sequence.shape[0] == SEQUENCE_LENGTH:
                sequences.append(sequence)
                labels.append(label_map[action])
        except Exception as e:
            print(f"  Warning: Error loading {seq_folder} in {action}: {e}")

if len(sequences) == 0:
    print("✗ Error: No data loaded!")
    exit()

X = np.array(sequences)
y = to_categorical(labels).astype(int)

print(f"✓ Successfully loaded {len(sequences)} sequences")
print(f"  Data shape: X={X.shape}, y={y.shape}")

# Split data (same split as training)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05, random_state=42)
print(f"  Train samples: {len(X_train)}, Test samples: {len(X_test)}")

# --- Make Predictions ---
print("\n[3/7] Generating predictions...")
y_pred_proba = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = np.argmax(y_test, axis=1)

print(f"✓ Predictions generated for {len(y_pred)} test samples")

# --- Calculate Metrics ---
print("\n[4/7] Calculating performance metrics...")

# Overall Accuracy
overall_accuracy = accuracy_score(y_true, y_pred)
print(f"✓ Overall Accuracy: {overall_accuracy:.4f} ({overall_accuracy*100:.2f}%)")

# Precision, Recall, F1-Score
# Get the unique classes present in test set
unique_test_classes = np.unique(np.concatenate([y_true, y_pred]))
precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average=None, labels=unique_test_classes, zero_division=0)
precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)

print(f"✓ Macro Average - Precision: {precision_macro:.4f}, Recall: {recall_macro:.4f}, F1: {f1_macro:.4f}")
print(f"✓ Weighted Average - Precision: {precision_weighted:.4f}, Recall: {recall_weighted:.4f}, F1: {f1_weighted:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred, labels=unique_test_classes)
print(f"✓ Confusion matrix computed: {cm.shape}")
print(f"  Classes in test set: {len(unique_test_classes)} out of {len(actions)} total classes")

# --- Generate Classification Report ---
print("\n[5/7] Generating detailed classification report...")
# Get the unique classes present in test set
unique_classes = np.unique(np.concatenate([y_true, y_pred]))
class_names = actions[unique_classes]
report = classification_report(y_true, y_pred, labels=unique_classes, target_names=class_names, digits=4, output_dict=True, zero_division=0)
report_text = classification_report(y_true, y_pred, labels=unique_classes, target_names=class_names, digits=4, zero_division=0)

print(report_text)

# Save classification report
report_path = os.path.join(OUTPUT_DIR, 'classification_report.txt')
with open(report_path, 'w', encoding='utf-8') as f:
    f.write("SIGN LANGUAGE RECOGNITION - CLASSIFICATION REPORT\n")
    f.write("="*80 + "\n")
    f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write(f"Model: {MODEL_PATH}\n")
    f.write(f"Test Samples: {len(X_test)}\n")
    f.write("="*80 + "\n\n")
    f.write(report_text)

print(f"✓ Classification report saved to: {report_path}")

# --- Create Visualizations ---
print("\n[6/7] Creating visualizations...")

# 1. Confusion Matrix Heatmap
plt.figure(figsize=(20, 18))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix - Sign Language Recognition', fontsize=16, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, 'confusion_matrix.png')
plt.savefig(cm_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ Confusion matrix saved to: {cm_path}")

# 2. Normalized Confusion Matrix
cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
plt.figure(figsize=(20, 18))
sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='RdYlGn', 
            xticklabels=class_names, yticklabels=class_names,
            vmin=0, vmax=1, cbar_kws={'label': 'Proportion'})
plt.title('Normalized Confusion Matrix - Sign Language Recognition', fontsize=16, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
cm_norm_path = os.path.join(OUTPUT_DIR, 'confusion_matrix_normalized.png')
plt.savefig(cm_norm_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ Normalized confusion matrix saved to: {cm_norm_path}")

# 3. Per-Class Performance Metrics
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Precision
axes[0, 0].bar(class_names, precision, color='steelblue', alpha=0.7)
axes[0, 0].axhline(y=precision_macro, color='red', linestyle='--', label=f'Macro Avg: {precision_macro:.3f}')
axes[0, 0].set_title('Precision per Class', fontsize=14, fontweight='bold')
axes[0, 0].set_ylabel('Precision', fontsize=11)
axes[0, 0].set_ylim([0, 1.05])
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].legend()
axes[0, 0].grid(axis='y', alpha=0.3)

# Recall
axes[0, 1].bar(class_names, recall, color='darkorange', alpha=0.7)
axes[0, 1].axhline(y=recall_macro, color='red', linestyle='--', label=f'Macro Avg: {recall_macro:.3f}')
axes[0, 1].set_title('Recall per Class', fontsize=14, fontweight='bold')
axes[0, 1].set_ylabel('Recall', fontsize=11)
axes[0, 1].set_ylim([0, 1.05])
axes[0, 1].tick_params(axis='x', rotation=45)
axes[0, 1].legend()
axes[0, 1].grid(axis='y', alpha=0.3)

# F1-Score
axes[1, 0].bar(class_names, f1, color='green', alpha=0.7)
axes[1, 0].axhline(y=f1_macro, color='red', linestyle='--', label=f'Macro Avg: {f1_macro:.3f}')
axes[1, 0].set_title('F1-Score per Class', fontsize=14, fontweight='bold')
axes[1, 0].set_ylabel('F1-Score', fontsize=11)
axes[1, 0].set_xlabel('Action Class', fontsize=11)
axes[1, 0].set_ylim([0, 1.05])
axes[1, 0].tick_params(axis='x', rotation=45)
axes[1, 0].legend()
axes[1, 0].grid(axis='y', alpha=0.3)

# Support (Sample Count)
axes[1, 1].bar(class_names, support, color='purple', alpha=0.7)
axes[1, 1].set_title('Support (Test Samples) per Class', fontsize=14, fontweight='bold')
axes[1, 1].set_ylabel('Number of Samples', fontsize=11)
axes[1, 1].set_xlabel('Action Class', fontsize=11)
axes[1, 1].tick_params(axis='x', rotation=45)
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
metrics_path = os.path.join(OUTPUT_DIR, 'per_class_metrics.png')
plt.savefig(metrics_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ Per-class metrics saved to: {metrics_path}")

# 4. ROC Curves (One-vs-Rest for multiclass)
print("  Computing ROC curves...")
n_classes = len(actions)

# Expand predictions to full class space for ROC calculation
y_test_full = y_test
y_pred_proba_full = y_pred_proba

# Compute ROC curve and ROC area for each class
fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(n_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test[:, i], y_pred_proba[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

# Compute micro-average ROC curve and ROC area
fpr["micro"], tpr["micro"], _ = roc_curve(y_test.ravel(), y_pred_proba.ravel())
roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

# Plot ROC curves for first 10 classes (to avoid clutter)
plt.figure(figsize=(14, 10))
colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'green', 'red', 
                'purple', 'brown', 'pink', 'gray', 'olive'])

for i, color in zip(range(min(10, len(unique_test_classes))), colors):
    actual_class_idx = unique_test_classes[i]
    plt.plot(fpr[actual_class_idx], tpr[actual_class_idx], color=color, lw=2,
             label=f'{actions[actual_class_idx]} (AUC = {roc_auc[actual_class_idx]:.3f})')

plt.plot(fpr["micro"], tpr["micro"], color='deeppink', linestyle='--', lw=3,
         label=f'Micro-average (AUC = {roc_auc["micro"]:.3f})')

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - First 10 Classes', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=9)
plt.grid(alpha=0.3)
plt.tight_layout()
roc_path = os.path.join(OUTPUT_DIR, 'roc_curves.png')
plt.savefig(roc_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ ROC curves saved to: {roc_path}")

# 5. AUC Distribution
plt.figure(figsize=(14, 8))
auc_values = [roc_auc[i] for i in unique_test_classes]
plt.bar(class_names, auc_values, color='teal', alpha=0.7)
plt.axhline(y=np.mean(auc_values), color='red', linestyle='--', 
            label=f'Mean AUC: {np.mean(auc_values):.3f}')
plt.title('AUC Score Distribution Across Classes', fontsize=14, fontweight='bold')
plt.ylabel('AUC Score', fontsize=12)
plt.xlabel('Action Class', fontsize=12)
plt.ylim([0, 1.05])
plt.xticks(rotation=45, ha='right')
plt.legend(fontsize=11)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
auc_dist_path = os.path.join(OUTPUT_DIR, 'auc_distribution.png')
plt.savefig(auc_dist_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ AUC distribution saved to: {auc_dist_path}")

# 6. Performance Summary Dashboard
fig = plt.figure(figsize=(18, 10))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# Overall metrics
ax1 = fig.add_subplot(gs[0, :])
ax1.axis('off')
summary_text = f"""
PERFORMANCE SUMMARY
{'='*100}

Overall Accuracy: {overall_accuracy:.4f} ({overall_accuracy*100:.2f}%)

Macro Averages:          Precision: {precision_macro:.4f}  |  Recall: {recall_macro:.4f}  |  F1-Score: {f1_macro:.4f}
Weighted Averages:       Precision: {precision_weighted:.4f}  |  Recall: {recall_weighted:.4f}  |  F1-Score: {f1_weighted:.4f}

Mean AUC (One-vs-Rest): {np.mean(auc_values):.4f}
Micro-average AUC:      {roc_auc["micro"]:.4f}

Total Classes: {n_classes}  |  Classes in Test Set: {len(unique_test_classes)}  |  Test Samples: {len(X_test)}  |  Train Samples: {len(X_train)}
"""
ax1.text(0.5, 0.5, summary_text, fontsize=11, family='monospace',
         ha='center', va='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

# Top 5 performing classes
ax2 = fig.add_subplot(gs[1, 0])
top_5_idx = np.argsort(f1)[-5:]
ax2.barh(actions[top_5_idx], f1[top_5_idx], color='green', alpha=0.7)
ax2.set_xlabel('F1-Score', fontsize=10)
ax2.set_title('Top 5 Best Performing Classes', fontsize=11, fontweight='bold')
ax2.set_xlim([0, 1])
ax2.grid(axis='x', alpha=0.3)

# Bottom 5 performing classes
ax3 = fig.add_subplot(gs[1, 1])
bottom_5_idx = np.argsort(f1)[:5]
ax3.barh(actions[bottom_5_idx], f1[bottom_5_idx], color='red', alpha=0.7)
ax3.set_xlabel('F1-Score', fontsize=10)
ax3.set_title('Bottom 5 Worst Performing Classes', fontsize=11, fontweight='bold')
ax3.set_xlim([0, 1])
ax3.grid(axis='x', alpha=0.3)

# Metric comparison
ax4 = fig.add_subplot(gs[1, 2])
metrics_comp = ['Accuracy', 'Precision\n(Macro)', 'Recall\n(Macro)', 'F1-Score\n(Macro)', 'Mean AUC']
values_comp = [overall_accuracy, precision_macro, recall_macro, f1_macro, np.mean(auc_values)]
bars = ax4.bar(metrics_comp, values_comp, color=['blue', 'steelblue', 'darkorange', 'green', 'teal'], alpha=0.7)
ax4.set_ylabel('Score', fontsize=10)
ax4.set_title('Overall Metrics Comparison', fontsize=11, fontweight='bold')
ax4.set_ylim([0, 1.05])
ax4.grid(axis='y', alpha=0.3)
# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}', ha='center', va='bottom', fontsize=9)

# Class distribution in test set
ax5 = fig.add_subplot(gs[2, :])
class_counts = np.bincount(y_true, minlength=n_classes)
ax5.bar(actions, class_counts, color='skyblue', alpha=0.7)
ax5.set_xlabel('Action Class', fontsize=11)
ax5.set_ylabel('Number of Test Samples', fontsize=11)
ax5.set_title('Class Distribution in Test Set', fontsize=11, fontweight='bold')
ax5.tick_params(axis='x', rotation=45)
ax5.grid(axis='y', alpha=0.3)

plt.suptitle('Sign Language Recognition - Performance Dashboard', 
             fontsize=16, fontweight='bold', y=0.98)
dashboard_path = os.path.join(OUTPUT_DIR, 'performance_dashboard.png')
plt.savefig(dashboard_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ Performance dashboard saved to: {dashboard_path}")

# --- Generate Insights ---
print("\n[7/7] Generating insights and analysis...")

insights = []

# 1. Best and worst performing classes
best_class_idx = np.argmax(f1)
worst_class_idx = np.argmin(f1)
insights.append(f"Best Performing Class: '{class_names[best_class_idx]}' (F1: {f1[best_class_idx]:.4f})")
insights.append(f"Worst Performing Class: '{class_names[worst_class_idx]}' (F1: {f1[worst_class_idx]:.4f})")

# 2. Classes with high confusion
confusion_threshold = 0.2
confused_pairs = []
for i in range(len(class_names)):
    for j in range(len(class_names)):
        if i != j and cm_normalized[i, j] > confusion_threshold:
            confused_pairs.append((class_names[i], class_names[j], cm_normalized[i, j]))

if confused_pairs:
    insights.append(f"\nClasses with High Confusion (>{confusion_threshold*100}% misclassification):")
    for true_label, pred_label, conf_rate in sorted(confused_pairs, key=lambda x: x[2], reverse=True)[:10]:
        insights.append(f"  - '{true_label}' often predicted as '{pred_label}' ({conf_rate*100:.1f}% of the time)")
else:
    insights.append("\nNo significant class confusion detected (all misclassification rates < 20%)")

# 3. Performance distribution
insights.append(f"\nPerformance Distribution:")
insights.append(f"  - Classes with F1 > 0.90: {np.sum(f1 > 0.90)} ({np.sum(f1 > 0.90)/len(f1)*100:.1f}%)")
insights.append(f"  - Classes with F1 between 0.70-0.90: {np.sum((f1 >= 0.70) & (f1 <= 0.90))}")
insights.append(f"  - Classes with F1 < 0.70: {np.sum(f1 < 0.70)} ({np.sum(f1 < 0.70)/len(f1)*100:.1f}%)")

# 4. AUC analysis
insights.append(f"\nAUC Analysis:")
insights.append(f"  - Mean AUC: {np.mean(auc_values):.4f}")
insights.append(f"  - Median AUC: {np.median(auc_values):.4f}")
min_auc_idx = np.argmin(auc_values)
max_auc_idx = np.argmax(auc_values)
insights.append(f"  - Min AUC: {np.min(auc_values):.4f} ({class_names[min_auc_idx]})")
insights.append(f"  - Max AUC: {np.max(auc_values):.4f} ({class_names[max_auc_idx]})")

# 5. Model performance assessment
insights.append(f"\nOverall Model Assessment:")
if overall_accuracy > 0.90:
    insights.append("  ✓ EXCELLENT: Model shows very strong performance (>90% accuracy)")
elif overall_accuracy > 0.80:
    insights.append("  ✓ GOOD: Model shows good performance (80-90% accuracy)")
elif overall_accuracy > 0.70:
    insights.append("  ⚠ MODERATE: Model shows moderate performance (70-80% accuracy)")
else:
    insights.append("  ✗ NEEDS IMPROVEMENT: Model performance is below 70% accuracy")

# Save insights
insights_text = "\n".join(insights)
print("\n" + "="*80)
print("KEY INSIGHTS")
print("="*80)
print(insights_text)

insights_path = os.path.join(OUTPUT_DIR, 'insights.txt')
with open(insights_path, 'w', encoding='utf-8') as f:
    f.write("SIGN LANGUAGE RECOGNITION - MODEL INSIGHTS\n")
    f.write("="*80 + "\n")
    f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    f.write("="*80 + "\n\n")
    f.write(insights_text)

print(f"\n✓ Insights saved to: {insights_path}")

# --- Save Detailed Metrics to JSON ---
metrics_dict = {
    "timestamp": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    "model_path": MODEL_PATH,
    "test_samples": int(len(X_test)),
    "train_samples": int(len(X_train)),
    "num_classes": int(n_classes),
    "overall_metrics": {
        "accuracy": float(overall_accuracy),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "mean_auc": float(np.mean(auc_values)),
        "micro_auc": float(roc_auc["micro"])
    },
    "per_class_metrics": {
        class_names[i]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1_score": float(f1[i]),
            "support": int(support[i]),
            "auc": float(auc_values[i])
        } for i in range(len(class_names))
    },
    "confused_pairs": [
        {"true_label": true_label, "predicted_label": pred_label, "confusion_rate": float(conf_rate)}
        for true_label, pred_label, conf_rate in confused_pairs
    ]
}

json_path = os.path.join(OUTPUT_DIR, 'metrics.json')
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(metrics_dict, f, indent=2, ensure_ascii=False)

print(f"✓ Metrics data saved to: {json_path}")

# --- Create CSV Export ---
df_metrics = pd.DataFrame({
    'Action': class_names,
    'Precision': precision,
    'Recall': recall,
    'F1-Score': f1,
    'Support': support,
    'AUC': auc_values
})

csv_path = os.path.join(OUTPUT_DIR, 'per_class_metrics.csv')
df_metrics.to_csv(csv_path, index=False)
print(f"✓ Per-class metrics CSV saved to: {csv_path}")

# --- Final Summary ---
print("\n" + "="*80)
print("EVALUATION COMPLETE!")
print("="*80)
print(f"\nAll results saved to: {os.path.abspath(OUTPUT_DIR)}")
print(f"\nGenerated files:")
print(f"  1. confusion_matrix.png - Full confusion matrix heatmap")
print(f"  2. confusion_matrix_normalized.png - Normalized confusion matrix")
print(f"  3. per_class_metrics.png - Precision, Recall, F1, Support charts")
print(f"  4. roc_curves.png - ROC curves for first 10 classes")
print(f"  5. auc_distribution.png - AUC scores across all classes")
print(f"  6. performance_dashboard.png - Comprehensive performance overview")
print(f"  7. classification_report.txt - Detailed classification report")
print(f"  8. insights.txt - Key findings and recommendations")
print(f"  9. metrics.json - Machine-readable metrics data")
print(f" 10. per_class_metrics.csv - Exportable metrics table")
print(f"\n" + "="*80)
