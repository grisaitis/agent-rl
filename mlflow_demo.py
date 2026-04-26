"""Demo module for tracking SGD training with MLflow.

This script demonstrates how to log training and test loss metrics to a local
MLflow server using a simple scikit-learn SGDClassifier on the Iris dataset.
"""

import numpy as np
import mlflow
from sklearn.datasets import load_iris
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
TRAIN_FRACTION = 0.80  # First 80 % of the ordered data is used for training
BATCH_SIZE = 16
N_EPOCHS = 25
LEARNING_RATE = 0.01
RANDOM_STATE = 42

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "sgd_classification_demo"


def load_and_split_data():
    """Load Iris and split deterministically: first k%% train, remainder test."""
    data = load_iris()
    X, y = data.data, data.target

    n_train = int(len(X) * TRAIN_FRACTION)
    X_train, X_test = X[:n_train], X[n_train:]
    y_train, y_test = y[:n_train], y[n_train:]

    print(
        f"Dataset loaded – {len(X)} total samples. "
        f"Train: {len(X_train)}, Test: {len(X_test)}"
    )
    return X_train, X_test, y_train, y_test


def train_step(model: SGDClassifier, X_batch: np.ndarray, y_batch: np.ndarray) -> None:
    """Perform a single SGD update on *model* using the provided batch."""
    model.partial_fit(X_batch, y_batch)


def eval_step(model: SGDClassifier, X: np.ndarray, y: np.ndarray) -> float:
    """Return the log-loss of *model* on the given data."""
    y_proba = model.predict_proba(X)
    return float(log_loss(y, y_proba))


def train_epoch(
    model: SGDClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    batch_size: int,
) -> float:
    """Run one epoch of SGD over the training set and return the average loss."""
    n_samples = len(X_train)
    rng = np.random.default_rng(RANDOM_STATE)
    indices = rng.permutation(n_samples)

    epoch_losses = []
    for start in range(0, n_samples, batch_size):
        end = start + batch_size
        batch_idx = indices[start:end]
        X_batch = X_train[batch_idx]
        y_batch = y_train[batch_idx]

        train_step(model, X_batch, y_batch)
        batch_loss = eval_step(model, X_batch, y_batch)
        epoch_losses.append(batch_loss)

    return float(np.mean(epoch_losses))


def evaluate(model: SGDClassifier, X_test: np.ndarray, y_test: np.ndarray) -> float:
    """Evaluate *model* on the held-out test set."""
    return eval_step(model, X_test, y_test)


def run_experiment() -> None:
    """Orchestrate data loading, training, evaluation and MLflow logging."""
    # -----------------------------------------------------------------------
    # MLflow setup
    # -----------------------------------------------------------------------
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # -----------------------------------------------------------------------
    # Data
    # -----------------------------------------------------------------------
    X_train, X_test, y_train, y_test = load_and_split_data()
    classes = np.unique(np.concatenate([y_train, y_test]))

    # -----------------------------------------------------------------------
    # Model initialisation
    # -----------------------------------------------------------------------
    model = SGDClassifier(
        loss="log_loss",
        learning_rate="constant",
        eta0=LEARNING_RATE,
        random_state=RANDOM_STATE,
        max_iter=1,
        tol=None,
        warm_start=True,
    )

    # Prime the model with a single partial_fit so that coef_ exists and all
    # classes are known.  This counts as "epoch 0".
    model.partial_fit(X_train, y_train, classes=classes)

    # -----------------------------------------------------------------------
    # Training loop with MLflow logging
    # -----------------------------------------------------------------------
    with mlflow.start_run() as run:
        # Log hyper-parameters once
        mlflow.log_param("train_fraction", TRAIN_FRACTION)
        mlflow.log_param("batch_size", BATCH_SIZE)
        mlflow.log_param("n_epochs", N_EPOCHS)
        mlflow.log_param("learning_rate", LEARNING_RATE)
        mlflow.log_param("model_type", "SGDClassifier")
        mlflow.log_param("loss_function", "log_loss")
        mlflow.log_param("dataset", "iris")
        mlflow.log_param("random_state", RANDOM_STATE)

        print(f"MLflow run started: {run.info.run_id}")

        for epoch in range(1, N_EPOCHS + 1):
            train_loss = train_epoch(model, X_train, y_train, BATCH_SIZE)
            test_loss = evaluate(model, X_test, y_test)

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("test_loss", test_loss, step=epoch)

            print(
                f"Epoch {epoch:02d}/{N_EPOCHS} – "
                f"train_loss: {train_loss:.4f}, test_loss: {test_loss:.4f}"
            )

        # Log the final model artifact
        mlflow.sklearn.log_model(model, artifact_path="model")
        print("Training complete. Model and metrics logged to MLflow.")


if __name__ == "__main__":
    run_experiment()
