import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve
)


def evaluate_model(model, X_test, y_test):

    os.makedirs("outputs", exist_ok=True)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 70)
    print("MODEL EVALUATION")
    print("=" * 70)

    # -------------------------------
    # Classification Report
    # -------------------------------
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions))

    # -------------------------------
    # Confusion Matrix
    # -------------------------------
    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Claim", "Claim"],
        yticklabels=["No Claim", "Claim"]
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png")
    plt.close()

    # -------------------------------
    # ROC Curve
    # -------------------------------
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))

    plt.plot(
        fpr,
        tpr,
        color="blue",
        linewidth=2,
        label=f"AUC = {roc_auc:.4f}"
    )

    plt.plot([0, 1], [0, 1], "r--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")

    plt.legend()

    plt.tight_layout()
    plt.savefig("outputs/roc_curve.png")
    plt.close()

    # -------------------------------
    # Precision Recall Curve
    # -------------------------------
    precision, recall, _ = precision_recall_curve(
        y_test,
        probabilities
    )

    plt.figure(figsize=(6, 5))

    plt.plot(
        recall,
        precision,
        color="green",
        linewidth=2
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")

    plt.tight_layout()
    plt.savefig("outputs/pr_curve.png")
    plt.close()

    # -------------------------------
    # Feature Importance
    # -------------------------------

    if hasattr(model, "feature_importances_"):

        feature_importance = list(
            zip(
                X_test.columns,
                model.feature_importances_
            )
        )

        feature_importance = sorted(
            feature_importance,
            key=lambda x: x[1],
            reverse=True
        )[:10]

        features = [x[0] for x in feature_importance]
        scores = [x[1] for x in feature_importance]

        plt.figure(figsize=(10, 6))

        sns.barplot(
            x=scores,
            y=features,
            orient="h"
        )

        plt.title("Top 10 Feature Importance")
        plt.xlabel("Importance Score")
        plt.ylabel("Features")

        plt.tight_layout()
        plt.savefig("outputs/top10_feature_importance.png")
        plt.close()

        print("\nTop 10 Important Features:")

        for feature, score in feature_importance:
            print(f"{feature:<35} {score:.4f}")

    print("\nGraphs saved inside the outputs folder.")
    print("=" * 70)