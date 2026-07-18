import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def preprocess(df):

    # Remove ID column
    df = df.drop(columns=["policy_id"])

    # Find categorical columns
    categorical_columns = df.select_dtypes(include=["object"]).columns

    print("\nCategorical Columns:")
    print(list(categorical_columns))

    # Encode categorical features
    label_encoders = {}

    for column in categorical_columns:
        encoder = LabelEncoder()
        df[column] = encoder.fit_transform(df[column])
        label_encoders[column] = encoder

    # Features and Target
    X = df.drop("is_claim", axis=1)
    y = df["is_claim"]

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    return X_train, X_test, y_train, y_test, label_encoders