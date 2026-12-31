
import os
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = ROOT / "data/processed/train.csv"
TEST_FILE = ROOT / "data/processed/test.csv"
MODEL_DIR = ROOT / "models"
PARAMS_FILE = ROOT / "params.yaml"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:////content/drive/MyDrive/TicketRouter-FDE/mlflow/mlflow.db"
)

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("ticket-router-fde")


def main():

    # Load parameters
    with open(PARAMS_FILE, "r") as file:
        params = yaml.safe_load(file)

    train_params = params["train"]

    # Load datasets
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train = train_df["text"]
    y_train = train_df["queue"]

    X_test = test_df["text"]
    y_test = test_df["queue"]

    # TF-IDF settings
    vectorizer_max_features = train_params["max_features"]
    ngram_min = train_params["ngram_min"]
    ngram_max = train_params["ngram_max"]

    # Random Forest pipeline
    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=vectorizer_max_features,
                ngram_range=(ngram_min, ngram_max),
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=train_params["n_estimators"],
                max_depth=train_params["max_depth"],
                min_samples_split=train_params["min_samples_split"],
                min_samples_leaf=train_params["min_samples_leaf"],
                max_features=train_params["max_features_rf"],
                class_weight=train_params["class_weight"],
                random_state=train_params["random_state"],
                n_jobs=train_params["n_jobs"]
            )
        )
    ])

    with mlflow.start_run(run_name="tfidf-random-forest"):

        # Log parameters
        mlflow.log_param("algorithm", "RandomForestClassifier")
        mlflow.log_param("vectorizer", "TF-IDF")
        mlflow.log_param("max_features", vectorizer_max_features)
        mlflow.log_param("ngram_range", f"{ngram_min},{ngram_max}")

        mlflow.log_param("n_estimators", train_params["n_estimators"])
        mlflow.log_param("max_depth", str(train_params["max_depth"]))
        mlflow.log_param("min_samples_split", train_params["min_samples_split"])
        mlflow.log_param("min_samples_leaf", train_params["min_samples_leaf"])
        mlflow.log_param("max_features_rf", train_params["max_features_rf"])
        mlflow.log_param("class_weight", train_params["class_weight"])
        mlflow.log_param("random_state", train_params["random_state"])

        mlflow.log_param("training_records", len(train_df))
        mlflow.log_param("testing_records", len(test_df))

        # Train model
        model.fit(X_train, y_train)

        # Predictions
        predictions = model.predict(X_test)

        # Evaluation
        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test, predictions,
            average="weighted",
            zero_division=0
        )

        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        print("\nRandom Forest Model Evaluation:")
        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)

        print("\nClassification Report:")
        print(classification_report(
            y_test, predictions, zero_division=0
        ))

        # Save model
        MODEL_DIR.mkdir(parents=True, exist_ok=True)

        model_path = MODEL_DIR / "ticket_router_model.pkl"

        joblib.dump(model, model_path)

        # Log saved model artifact
        mlflow.log_artifact(
            str(model_path),
            artifact_path="model"
        )

        # Log model to MLflow
        mlflow.sklearn.log_model(
            sk_model=model,
            name="ticket-router-model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]
        )

        print("\nModel saved:", model_path)
        print("MLflow tracking URI:", TRACKING_URI)


if __name__ == "__main__":
    main()
