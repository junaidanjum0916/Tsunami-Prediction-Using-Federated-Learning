# Save the plotting script to a .py file for local use
script_content = """
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

# Data from Excel extraction
models = ['KNN', 'SVM', 'RF', 'XGBoost', 'LR', 'GB', 'NB', 'MLP']

fl_acc = [66.44, 69.18, 63.70, 61.64, 71.92, 66.44, 72.60, 72.60]
fl_f1 = [0.5525, 0.5337, 0.4636, 0.4739, 0.4409, 0.5151, 0.5321, 0.4206]
fl_prec = [0.5579, 0.5625, 0.4664, 0.5447, 0.5303, 0.5278, 0.6231, 0.3630]
fl_recall = [0.5509, 0.5387, 0.4776, 0.5384, 0.5031, 0.5198, 0.5467, 0.5000]

fl_raw_acc = [67.81, 72.60, 63.70, 65.75, 71.92, 66.44, 72.60, 72.60]
fl_raw_f1 = [0.4877, 0.4438, 0.4636, 0.5391, 0.4409, 0.5151, 0.5321, 0.4206]
fl_raw_prec = [0.5114, 0.6146, 0.4664, 0.5447, 0.5303, 0.5278, 0.6231, 0.3630]
fl_raw_recall = [0.5059, 0.5078, 0.4776, 0.5384, 0.5031, 0.5198, 0.5467, 0.5000]

nonfl_acc = [67.81, 72.60, 63.70, 65.75, 71.92, 66.44, 72.60, 72.60]
nonfl_f1 = [0.4877, 0.4438, 0.4636, 0.5391, 0.4409, 0.5151, 0.5321, 0.4206]
nonfl_prec = [0.5114, 0.6146, 0.4664, 0.5447, 0.5303, 0.5278, 0.6231, 0.3630]
nonfl_recall = [0.5059, 0.5078, 0.4776, 0.5384, 0.5031, 0.5198, 0.5467, 0.5000]

x = np.arange(len(models))
width = 0.35

output_dir = "figures"
os.makedirs(output_dir, exist_ok=True)

# Helper to plot and save
def plot_and_save(data1, data2, label1, label2, ylabel, title, filename):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width/2, data1, width, label=label1)
    ax.bar(x + width/2, data2, width, label=label2)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45)
    ax.set_ylabel(ylabel)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{output_dir}/{filename}.png", dpi=300)
    plt.close()

# FL vs Non-FL
plot_and_save(fl_acc, nonfl_acc, "FL (Tuned)", "Non-FL", "Accuracy", "Accuracy: FL vs Non-FL", "fl_vs_nonfl_accuracy")
plot_and_save(fl_f1, nonfl_f1, "FL (Tuned)", "Non-FL", "F1 Score", "F1 Score: FL vs Non-FL", "fl_vs_nonfl_f1")
plot_and_save(fl_prec, nonfl_prec, "FL (Tuned)", "Non-FL", "Precision", "Precision: FL vs Non-FL", "fl_vs_nonfl_precision")
plot_and_save(fl_recall, nonfl_recall, "FL (Tuned)", "Non-FL", "Recall", "Recall: FL vs Non-FL", "fl_vs_nonfl_recall")

# FL Raw vs Tuned
plot_and_save(fl_raw_acc, fl_acc, "FL (Raw)", "FL (Tuned)", "Accuracy", "Accuracy: Before vs After Tuning (FL)", "fl_before_after_accuracy")
plot_and_save(fl_raw_f1, fl_f1, "FL (Raw)", "FL (Tuned)", "F1 Score", "F1 Score: Before vs After Tuning (FL)", "fl_before_after_f1")
plot_and_save(fl_raw_prec, fl_prec, "FL (Raw)", "FL (Tuned)", "Precision", "Precision: Before vs After Tuning (FL)", "fl_before_after_precision")
plot_and_save(fl_raw_recall, fl_recall, "FL (Raw)", "FL (Tuned)", "Recall", "Recall: Before vs After Tuning (FL)", "fl_before_after_recall")
"""

script_path = "/generate_fl_comparison_graphs.py"
with open("generate_fl_comparison_graphs.py", "w") as f:
    f.write(script_content)

script_path
