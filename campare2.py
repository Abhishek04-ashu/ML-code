import matplotlib.pyplot as plt
import pandas as pd

# Import run() functions from your four scripts
from lenearregresion import run as run_lr
from decisiontree import run as run_dt
from randomforest import run as run_rf
from Svm import run as run_svm

# Collect results
models = [
    run_lr(show_plot=False, verbose=False),
    run_dt(show_plot=False, verbose=False),
    run_rf(show_plot=False, verbose=False),
    run_svm(show_plot=False, verbose=False),
]

# Build DataFrame
df = pd.DataFrame(models)[["model", "accuracy", "f1", "auc"]]
df = df.sort_values(by="auc", ascending=False).reset_index(drop=True)

# Print comparison
print("=== Model Comparison by (AUC) ===")
print(df.to_string(index=False, float_format='{:0.4f}'.format))

# Save to CSV
df.to_csv("compare.csv", index=False)

# Plot
df_plot = df.set_index("model")
df_plot[["auc", "f1", "accuracy"]].plot.bar(rot=45)
plt.title("Model Comparison")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig("Final.png")
plt.show()