from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .config import MODEL_PATH, RESULTS_DIR
from .data_loader import iter_test_chunks, split_files
from .feature_extractor import FeatureExtractionError, extract_features


def load_models(model_path=MODEL_PATH):
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # ta7meel el models b joblib
    models = joblib.load(model_path)
    if not models:
        raise ValueError("Loaded model dictionary is empty.")
    return models


def score_features(features, models):
    scores = {}
    # 7sab avg log-likelihood l kol speaker
    for speaker_id, gmm in models.items():
        scores[speaker_id] = float(gmm.score(features))
    return scores


def predict_speaker(features, models):
    scores = score_features(features, models)
    # e5tyar el speaker b a3la score
    best_speaker = max(scores, key=scores.get)
    return best_speaker, scores[best_speaker], scores


def plot_confusion_matrix(cm, labels, save_path):
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # rasm el confusion matrix
    size = max(8, len(labels) * 0.45)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ticks = list(range(len(labels)))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted Speaker")
    ax.set_ylabel("Actual Speaker")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def evaluate_models(models, test_chunks, results_dir=RESULTS_DIR):
    y_true = []
    y_pred = []
    skipped = 0

    for audio_chunk, true_speaker in test_chunks:
        if true_speaker not in models:
            skipped += 1
            continue

        try:
            # ta7wel el chunk l MFCC
            features = extract_features(audio_chunk)
        except FeatureExtractionError:
            # skip el chunks el silent
            skipped += 1
            continue

        pred_speaker, _, _ = predict_speaker(features, models)
        y_true.append(true_speaker)
        y_pred.append(pred_speaker)

    if not y_true:
        raise ValueError("No valid test chunks could be evaluated.")

    labels = sorted(set(y_true) | set(y_pred))

    # 7sab accuracy w precision w recall
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report_text = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "evaluation_report.txt"
    cm_path = results_dir / "confusion_matrix.png"

    lines = [
        "Speaker Identification Evaluation Report",
        f"Evaluated chunks: {len(y_true)}",
        f"Skipped chunks: {skipped}",
        f"Overall Accuracy: {accuracy * 100:.2f}%",
        f"Macro Precision: {precision:.4f}",
        f"Macro Recall: {recall:.4f}",
        f"Macro F1-Score: {f1:.4f}",
        "",
        "Per-Speaker Report:",
        report_text,
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    plot_confusion_matrix(cm, labels, cm_path)

    return {
        "total_chunks": len(y_true),
        "skipped_chunks": skipped,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "report_path": report_path,
        "cm_path": cm_path,
    }


def main():
    models = load_models(MODEL_PATH)
    _, test_files = split_files()
    metrics = evaluate_models(models, iter_test_chunks(test_files), RESULTS_DIR)

    print(f"Evaluated chunks: {metrics['total_chunks']} | Skipped: {metrics['skipped_chunks']}")
    print(f"Overall Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print(f"Macro Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f} | F1: {metrics['f1']:.4f}")
    print(f"Report saved to: {metrics['report_path']}")
    print(f"Confusion matrix saved to: {metrics['cm_path']}")


if __name__ == "__main__":
    main()
