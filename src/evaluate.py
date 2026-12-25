"""Accuracy, precision, recall and F1-score."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from .config import CLASSES, NUM_CLASSES


def metrics(y, pred):
    """Overall scores. Macro = the plain mean over the 8 classes."""
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(NUM_CLASSES), average="macro", zero_division=0)
    return {"accuracy": float((y == pred).mean()), "precision": float(p), "recall": float(r), "f1": float(f)}


def per_class(y, pred):
    """Precision, recall and F1-score of every class."""
    cm = confusion_matrix(y, pred, labels=range(NUM_CLASSES))
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    prec, rec = tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1)
    return pd.DataFrame({
        "class": CLASSES, "precision": prec, "recall": rec,
        "f1": 2 * prec * rec / np.maximum(prec + rec, 1e-9), "images": cm.sum(1),
    })
