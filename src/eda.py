from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from src.data import clean, NUMERIC

def main():
    out = Path("artifacts/eda"); out.mkdir(parents=True, exist_ok=True)
    df = clean()
    df.to_csv("data/heart_clean.csv", index=False)
    df[NUMERIC].hist(figsize=(10, 7), bins=20); plt.tight_layout(); plt.savefig(out / "histograms.png", dpi=160); plt.close()
    plt.figure(figsize=(11, 9)); sns.heatmap(df.corr(), cmap="vlag", center=0, annot=True, fmt=".1f", annot_kws={"size": 7}); plt.tight_layout(); plt.savefig(out / "correlation.png", dpi=160); plt.close()
    sns.countplot(data=df, x="target"); plt.xlabel("Heart disease (0 = absent, 1 = present)"); plt.ylabel("Patients"); plt.tight_layout(); plt.savefig(out / "class_balance.png", dpi=160); plt.close()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    sns.boxplot(data=df, x="target", y="age", ax=axes[0], hue="target", legend=False)
    axes[0].set(xlabel="Disease outcome", ylabel="Age (years)", title="Age by outcome")
    sns.boxplot(data=df, x="target", y="thalach", ax=axes[1], hue="target", legend=False)
    axes[1].set(xlabel="Disease outcome", ylabel="Maximum heart rate", title="Heart rate by outcome")
    fig.suptitle("Feature relationships with disease outcome"); fig.tight_layout(); fig.savefig(out / "feature_relationships.png", dpi=160); plt.close(fig)
    (out / "summary.txt").write_text(df.describe(include="all").to_string() + "\n\nMissing values:\n" + df.isna().sum().to_string())
if __name__ == "__main__": main()
