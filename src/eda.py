import os

import matplotlib.pyplot as plt
import seaborn as sns


def perform_eda(df):

    os.makedirs("outputs", exist_ok=True)

    # ----------------------------
    # Dataset Information
    # ----------------------------
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print("\nShape:", df.shape)
    print("\nData Types")
    print(df.dtypes)

    print("\nStatistical Summary")
    print(df.describe())

    # ----------------------------
    # Class Distribution
    # ----------------------------

    plt.figure(figsize=(6,5))

    sns.countplot(x="is_claim", data=df)

    plt.title("Claim Distribution")
    plt.xlabel("Claim")
    plt.ylabel("Count")

    plt.savefig("outputs/class_distribution.png")
    plt.close()

    # ----------------------------
    # Correlation Heatmap
    # ----------------------------

    plt.figure(figsize=(16,12))

    corr = df.corr(numeric_only=True)

    sns.heatmap(
        corr,
        cmap="coolwarm",
        linewidths=0.5
    )

    plt.title("Correlation Heatmap")

    plt.savefig("outputs/correlation_heatmap.png")
    plt.close()

    # ----------------------------
    # Numerical Feature Histograms
    # ----------------------------

    numeric_columns = df.select_dtypes(
        include=["int64", "float64"]
    ).columns

    for column in numeric_columns:

        plt.figure(figsize=(6,4))

        sns.histplot(df[column], kde=True)

        plt.title(column)

        plt.savefig(f"outputs/{column}.png")

        plt.close()

    print("\nEDA Completed Successfully.")