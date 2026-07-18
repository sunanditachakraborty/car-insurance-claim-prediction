import os
import joblib

from imblearn.over_sampling import SMOTE

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


def train_models(X_train, X_test, y_train, y_test):

    os.makedirs("models", exist_ok=True)

    # --------------------------
    # Handle Imbalance
    # --------------------------

    smote = SMOTE(random_state=42)

    X_train_smote, y_train_smote = smote.fit_resample(
        X_train,
        y_train
    )

    print("\nTraining Samples Before SMOTE :", len(X_train))
    print("Training Samples After SMOTE :", len(X_train_smote))

    # --------------------------
    # Models
    # --------------------------

    models = {

        "Logistic Regression":
        LogisticRegression(max_iter=1000),

        "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            random_state=42
        ),

        "XGBoost":
        XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            random_state=42,
            eval_metric="logloss"
        )

    }

    best_model = None
    best_auc = 0

    print("\n")
    print("="*70)
    print("MODEL PERFORMANCE")
    print("="*70)

    for name, model in models.items():

        print(f"\n{name}")

        model.fit(X_train_smote, y_train_smote)

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:,1]

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(y_test, predictions)

        recall = recall_score(y_test, predictions)

        f1 = f1_score(y_test, predictions)

        auc = roc_auc_score(
            y_test,
            probabilities
        )

        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1 Score : {f1:.4f}")
        print(f"ROC AUC  : {auc:.4f}")

        if auc > best_auc:

            best_auc = auc
            best_model = model
    print(f"\nBest Model: {type(best_model).__name__}")
    print(f"Best ROC-AUC: {best_auc:.4f}")
    joblib.dump(
        best_model,
        "models/best_model.pkl"
    )

    print("\nBest Model Saved Successfully!")

    return best_model