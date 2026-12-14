"""Train, diagnose and export the dogs-vs-cats classifier.

    python train.py                      # uses data/raw (see README), runs everything
    python train.py --data path/to/imgs  # your own folder of cat/dog photos
    python train.py --force              # ignore cached results and retrain every model

What it does
------------
1. Finds the photos, labels them, and splits them 70/15/15 (train / validation / test).
2. Trains several models and DIAGNOSES each one from its training vs validation balanced accuracy:
     underfit : cannot even fit the training photos      (train balanced accuracy < 0.88)
     overfit  : much better on training than unseen photos (gap > 0.06)
     ok       : neither
   - tiny CNN                  -> expected to underfit (too small)
   - plain CNN                 -> expected to overfit  (memorises the training photos)
   - regularised CNN           -> same size, fixed with augmentation, dropout, weight decay, early stopping
   - MobileNetV2 transfer heads-> pretrained ImageNet features + a small classifier
3. Picks the best 'ok' transfer model by validation score, exports it to ONNX, and scores it ONCE on the
   untouched test set.
Results are cached in cache/results/, so an interrupted run resumes where it stopped.
"""
import argparse
import json
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from src.config import CACHE_DIR, CLASSES, GUARD_PATH, IMG_SIZE, METRICS_PATH, MODEL_PATH, RAW_DIR, SEED  # noqa: E402

RESULTS_DIR = CACHE_DIR / "results"
UNDERFIT_BELOW = 0.88        # train balanced accuracy below this -> underfit
OVERFIT_ABOVE = 0.06         # train minus validation balanced accuracy above this -> overfit
BATCH = 32


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ metrics
def evaluate(y, p):
    """Everything worth knowing about a binary classifier on imbalanced data."""
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    recall_cat, recall_dog = tn / (tn + fp), tp / (tp + fn)
    eps = 1e-7
    loss = float(-np.mean(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1))))
    return {"accuracy": float((pred == y).mean()), "balanced_accuracy": float((recall_cat + recall_dog) / 2),
            "recall_cat": float(recall_cat), "recall_dog": float(recall_dog),
            "precision_cat": float(precision_score(y, pred, pos_label=0)),
            "precision_dog": float(precision_score(y, pred, pos_label=1)),
            "f1_cat": float(f1_score(y, pred, pos_label=0)), "f1_dog": float(f1_score(y, pred, pos_label=1)),
            "roc_auc": float(roc_auc_score(y, p)), "loss": loss,
            "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def diagnose(train_bal, val_bal):
    if train_bal - val_bal > OVERFIT_ABOVE:
        return "overfit"
    if train_bal < UNDERFIT_BELOW:
        return "underfit"
    return "ok"


def class_weights(y):
    n = len(y)
    return {c: n / (2 * (y == c).sum()) for c in (0, 1)}


# ------------------------------------------------------------------ data
def prepare(data_dir):
    from src.data import add_splits, build_cache, load_cache, scan_dataset
    df = add_splits(scan_dataset(data_dir))
    build_cache(df)
    meta, x224, x128 = load_cache()
    log(f"{len(meta):,} photos | cats {int((meta.label == 0).sum()):,} / dogs {int((meta.label == 1).sum()):,} | "
        + " / ".join(f"{s} {int((meta.split == s).sum()):,}" for s in ("train", "val", "test")))
    idx = {s: np.where(meta["split"].to_numpy() == s)[0] for s in ("train", "val", "test")}
    y = meta["label"].to_numpy().astype("float32")
    return meta, x224, x128, idx, y


# ------------------------------------------------------------------ stage 1: CNNs trained from scratch
def train_scratch(name, builder, x, idx, y, epochs, early_stop, force):
    import keras
    out = RESULTS_DIR / f"{name}.json"
    if out.exists() and not force:
        log(f"{name}: cached")
        return json.loads(out.read_text())
    keras.utils.set_random_seed(SEED)
    model = builder()
    model.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=["accuracy"])
    callbacks = []
    if early_stop:
        callbacks = [keras.callbacks.EarlyStopping("val_loss", patience=8, restore_best_weights=True),
                     keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=3, min_lr=1e-5)]
    t0 = time.time()
    hist = model.fit(x[idx["train"]], y[idx["train"]], validation_data=(x[idx["val"]], y[idx["val"]]),
                     epochs=epochs, batch_size=BATCH, class_weight=class_weights(y[idx["train"]]),
                     callbacks=callbacks, verbose=2)
    res = {"name": name, "params": int(model.count_params()), "epochs_run": len(hist.history["loss"]),
           "seconds": round(time.time() - t0), "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()}}
    for split in ("train", "val", "test"):                       # clean predictions (no augmentation / dropout)
        res[split] = evaluate(y[idx[split]], model.predict(x[idx[split]], batch_size=128, verbose=0)[:, 0])
    res["status"] = diagnose(res["train"]["balanced_accuracy"], res["val"]["balanced_accuracy"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    log(f"{name}: train {res['train']['balanced_accuracy']:.3f} | val {res['val']['balanced_accuracy']:.3f} "
        f"| {res['status'].upper()} ({res['seconds']}s)")
    return res


# ------------------------------------------------------------------ stage 2: transfer learning
def extract_features(base, x224, rows, flip=False):
    chunks = []
    for i in range(0, len(rows), 64):
        batch = np.asarray(x224[rows[i:i + 64]], dtype="float32")
        if flip:
            batch = batch[:, :, ::-1]
        chunks.append(base.predict(batch / 127.5 - 1.0, verbose=0))
    return np.concatenate(chunks)


def get_features(base, x224, idx, force):
    feats = {}
    for key, split, flip in (("train", "train", False), ("train_flip", "train", True),
                             ("val", "val", False), ("test", "test", False)):
        path = CACHE_DIR / f"feats_{key}.npy"
        if path.exists() and not force:
            feats[key] = np.load(path)
            continue
        t0 = time.time()
        feats[key] = extract_features(base, x224, idx[split], flip)
        np.save(path, feats[key])
        log(f"features '{key}': {feats[key].shape} in {time.time() - t0:.0f}s")
    return feats


HEADS = {  # name -> (head kind, epochs, early stopping)
    "transfer_linear": ("linear", 80, True),
    "transfer_mlp": ("mlp", 80, True),
    "transfer_big_unregularised": ("mlp_unregularised", 60, False),
}


def train_heads(feats, idx, y, force):
    import keras
    from src.models import build_head
    ytr = np.concatenate([y[idx["train"]], y[idx["train"]]])          # originals + mirrored copies
    xtr = np.concatenate([feats["train"], feats["train_flip"]])
    results, trained = {}, {}
    for name, (kind, epochs, early) in HEADS.items():
        out = RESULTS_DIR / f"{name}.json"
        keras.utils.set_random_seed(SEED)
        head = build_head(kind)
        if out.exists() and not force:
            results[name] = json.loads(out.read_text())
            head.build((None, feats["train"].shape[1]))
            if (CACHE_DIR / f"{name}.weights.h5").exists():
                head.load_weights(CACHE_DIR / f"{name}.weights.h5")
                trained[name] = (kind, head)
            log(f"{name}: cached")
            continue
        head.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=["accuracy"])
        cbs = [keras.callbacks.EarlyStopping("val_loss", patience=6, restore_best_weights=True)] if early else []
        t0 = time.time()
        hist = head.fit(xtr, ytr, validation_data=(feats["val"], y[idx["val"]]), epochs=epochs, batch_size=64,
                        class_weight=class_weights(ytr), callbacks=cbs, verbose=0)
        res = {"name": name, "params": int(head.count_params()), "epochs_run": len(hist.history["loss"]),
               "seconds": round(time.time() - t0),
               "history": {k: [float(v) for v in vs] for k, vs in hist.history.items()}}
        for split, f in (("train", feats["train"]), ("val", feats["val"]), ("test", feats["test"])):
            res[split] = evaluate(y[idx[split]], head.predict(f, verbose=0)[:, 0])
        res["status"] = diagnose(res["train"]["balanced_accuracy"], res["val"]["balanced_accuracy"])
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res))
        head.save_weights(CACHE_DIR / f"{name}.weights.h5")
        results[name], trained[name] = res, (kind, head)
        log(f"{name}: train {res['train']['balanced_accuracy']:.3f} | val {res['val']['balanced_accuracy']:.3f} "
            f"| {res['status'].upper()} ({res['seconds']}s)")
    return results, trained


# ------------------------------------------------------------------ export + final test
def export_and_test(base, results, trained, feats, x224, idx, y):
    import onnxruntime as ort
    from src.guard import FeatureGuard
    from src.models import assemble_deployable, build_head

    eligible = [n for n in trained if results[n]["status"] == "ok"]
    if not eligible:
        raise SystemExit("No transfer model passed the underfit/overfit checks.")
    best = max(eligible, key=lambda n: (round(results[n]["val"]["balanced_accuracy"], 4), -results[n]["val"]["loss"]))
    log(f"Selected for deployment: {best}")
    kind, head = trained[best]
    final_head = build_head(kind)
    final_head.build((None, feats["train"].shape[1]))
    final_head.set_weights(head.get_weights())
    model = assemble_deployable(base, final_head)
    model.predict(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), "float32"), verbose=0)        # Keras must "see" the model once
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.export(str(MODEL_PATH), format="onnx")

    sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    name_in = sess.get_inputs()[0].name

    def run(rows):
        probs, fs = [], []
        for i in range(0, len(rows), 64):
            p, f = sess.run(None, {name_in: np.asarray(x224[rows[i:i + 64]], dtype="float32")})
            probs.append(p[:, 0])
            fs.append(f)
        return np.concatenate(probs), np.concatenate(fs)

    p_val, f_val = run(idx["val"])
    p_test, f_test = run(idx["test"])
    parity = float(np.abs(p_test - head.predict(feats["test"], verbose=0)[:, 0]).max())
    log(f"ONNX vs Keras head, max difference on test photos: {parity:.2e}")
    final = {"val": evaluate(y[idx["val"]], p_val), "test": evaluate(y[idx["test"]], p_test)}

    guard = FeatureGuard.fit(feats["train"], f_val)
    guard.save(GUARD_PATH)
    flagged = float(guard.is_unusual(f_test).mean())
    log(f"guard threshold {guard.threshold:.3f}; flags {flagged:.2%} of genuine test photos")
    return best, final, {"onnx_keras_max_diff": parity, "guard_threshold": guard.threshold,
                         "guard_false_flag_rate_test": flagged}


# ------------------------------------------------------------------ plot
def plot_curves(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(results)
    cols = 3
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.2 * rows), sharey=True)
    colour = {"ok": "#16a34a", "overfit": "#dc2626", "underfit": "#d97706"}
    for ax, name in zip(np.ravel(axes), names):
        h, r = results[name]["history"], results[name]
        ax.plot(h["accuracy"], label="train (during training)", color="#2563eb")
        ax.plot(h["val_accuracy"], label="validation", color="#f97316")
        ax.set_title(f"{name.replace('_', ' ')}\n{r['status'].upper()}", fontsize=10, color=colour[r["status"]])
        ax.set_xlabel("epoch")
        ax.set_ylim(0.5, 1.01)
        ax.grid(alpha=0.25)
    for ax in np.ravel(axes)[len(names):]:
        ax.axis("off")
    np.ravel(axes)[0].set_ylabel("accuracy")
    np.ravel(axes)[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


# ------------------------------------------------------------------ main
def main(data_dir=RAW_DIR, force=False):
    import keras
    from src.models import mobilenet_backbone, plain_cnn, regularised_cnn, tiny_cnn
    keras.utils.set_random_seed(SEED)
    meta, x224, x128, idx, y = prepare(data_dir)
    majority = float(max((y == 0).mean(), (y == 1).mean()))

    results = {
        "tiny_cnn": train_scratch("tiny_cnn", tiny_cnn, x128, idx, y, 12, False, force),
        "plain_cnn": train_scratch("plain_cnn", plain_cnn, x128, idx, y, 16, False, force),
        "regularised_cnn": train_scratch("regularised_cnn", regularised_cnn, x128, idx, y, 25, True, force),
    }

    base = mobilenet_backbone()
    feats = get_features(base, x224, idx, force)
    head_results, trained = train_heads(feats, idx, y, force)
    results.update(head_results)

    best, final, extra = export_and_test(base, results, trained, feats, x224, idx, y)
    plot_curves(results, METRICS_PATH.parent.parent / "docs" / "learning_curves.png")

    summary = {n: {"status": r["status"], "params": r["params"], "epochs_run": r["epochs_run"],
                   "train_balanced_accuracy": r["train"]["balanced_accuracy"],
                   "val_balanced_accuracy": r["val"]["balanced_accuracy"],
                   "test_balanced_accuracy": r["test"]["balanced_accuracy"],
                   "test_accuracy": r["test"]["accuracy"]} for n, r in results.items()}
    metrics = {"dataset": {"photos": int(len(meta)), "cats": int((meta.label == 0).sum()),
                           "dogs": int((meta.label == 1).sum()), "majority_class_accuracy": majority,
                           **{f"{s}_photos": int(len(idx[s])) for s in idx}},
               "selected": best, "candidates": summary, "final_val": final["val"], "final_test": final["test"],
               **extra, "history": {n: r["history"] for n, r in results.items()}}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    t = final["test"]
    log(f"FINAL test: accuracy {t['accuracy']:.4f} | balanced {t['balanced_accuracy']:.4f} | AUC {t['roc_auc']:.4f} "
        f"| cat recall {t['recall_cat']:.3f} | dog recall {t['recall_dog']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(RAW_DIR), help="folder with cat and dog photos")
    ap.add_argument("--force", action="store_true", help="retrain everything, ignoring cached results")
    a = ap.parse_args()
    main(a.data, a.force)
