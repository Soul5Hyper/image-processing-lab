"""Train two isolated-symbol classifiers and evaluate them on held-out images."""
import json
import string
import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

AUTHOR = "Mustak ahamed sk"
CODE = "BWU/BCA/23/762"


def normalize(image):
    """Crop foreground ink and center it in a square with a two-pixel margin."""
    gray = np.uint8(image)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(np.r_[mask[0], mask[-1], mask[:, 0], mask[:, -1]]) > 127:
        mask = 255 - mask
        gray = 255 - gray
    x, y, w, h = cv2.boundingRect(mask)
    if not w:
        raise ValueError("No ink detected")
    side = max(w, h)
    canvas = np.zeros((side, side), np.uint8)
    a, b = (side-h)//2, (side-w)//2
    canvas[a:a+h, b:b+w] = gray[y:y+h, x:x+w]
    return np.pad(cv2.resize(canvas, (16, 16), interpolation=cv2.INTER_AREA), 2)


def letters():
    rng = np.random.default_rng(762)
    for label in string.ascii_uppercase:
        for i in range(80):
            font = [0, 2, 3, 7, 6][i % 5]
            thickness = int(rng.integers(1, 5))
            img = np.zeros((80, 80), np.uint8)
            cv2.putText(img, label, (13, 60), font, 1.8, 255, thickness, cv2.LINE_AA)
            matrix = cv2.getRotationMatrix2D((40, 40), rng.uniform(-16, 16), 1)
            matrix[0, 1] += rng.uniform(-0.16, 0.16)
            yield cv2.warpAffine(img, matrix, (80, 80)), label


def features(images):
    return np.stack([normalize(im).ravel() for im in images]) / 255.


def run():
    data = load_digits()
    glyphs, labels = zip(*letters())
    results = {"student": AUTHOR, "code": CODE}
    models = {}
    fig, axes = plt.subplots(2, 6, figsize=(10, 4))
    fig.suptitle(f"{AUTHOR}   /   {CODE}", weight="bold", color="#143552")
    for row, (kind, images, targets) in enumerate([
        ("digits", data.images * (255 / 16), data.target.astype(str)),
        ("letters", np.asarray(glyphs), np.asarray(labels))
    ]):
        train, test = train_test_split(np.arange(len(targets)), test_size=.2,
                                       stratify=targets, random_state=762)
        if kind == "letters":
            # Reserve Script Simplex for evaluation.
            indices = np.arange(len(targets))
            train, test = indices[indices % 5 != 4], indices[indices % 5 == 4]
        X = features(images)
        model = SVC(C=10).fit(X[train], targets[train])
        models[kind] = model
        actual = targets[test]
        pred = model.predict(X[test])
        scores = classification_report(actual, pred, output_dict=True, zero_division=0)
        scores.update(train=len(train), test=len(test), errors=int(sum(pred != actual)),
                      matrix=confusion_matrix(actual, pred).tolist(), classes=model.classes_.tolist())
        results[kind] = scores
        print(AUTHOR, CODE, kind, round(scores["accuracy"], 4), scores["errors"], "errors")
        examples = list(np.where(actual == pred)[0][np.linspace(0, sum(actual == pred)-1, 4, dtype=int)]) + list(np.where(actual != pred)[0][::max(1, sum(actual != pred)//2)][:2])
        for ax in axes[row]:
            ax.axis("off")
        for ax, j in zip(axes[row], examples):
            ax.imshow(X[test[j]].reshape(20, 20), cmap="gray_r", interpolation="nearest")
            ax.set_title(f"{actual[j]} → {pred[j]}", color="#00675d" if actual[j] == pred[j] else "#a33422")
    fig.text(.5, .04, "True label → prediction     /     Handwritten digits above, synthetic letters below",
             ha="center")
    fig.subplots_adjust(top=.81, bottom=.13, hspace=.52)
    fig.savefig("predictions.png", dpi=160)
    plt.close(fig)
    Path("metrics.json").write_text(json.dumps(results, indent=2))
    return models


if __name__ == "__main__":
    models = run()
    if "IPython" not in sys.modules and len(sys.argv) > 1:
        if len(sys.argv) != 3 or sys.argv[1] not in models:
            raise SystemExit("Usage: python recognition.py [digits|letters image.png]")
        img = cv2.imread(sys.argv[2], cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Cannot read image")
        print(AUTHOR, CODE, "Prediction", models[sys.argv[1]].predict(features([img]))[0])
