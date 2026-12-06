"""Modules 2-3 + TinyML conversion - MobileNetV2 leaf classifier.

Best run on Google Colab (free GPU):  !pip install tensorflow scikit-learn
    python training/train_leaf_classifier.py --data data/leaf_images --epochs 15

Expects:
    data/leaf_images/{healthy,stressed,diseased}/*.jpg
    data/leaf_images/metadata.csv   (optional but strongly recommended)
        columns: filename, leaf_id, plant_id, date, class
        -> lets us split BY LEAF so photos of the same leaf never appear in both
           train and test (guide section 5). Without it, the split is by file.

Outputs in models/leaf_classifier/:
    leaf_model.keras, classes.json, leaf_float.tflite, leaf_int8.tflite
and results/leaf_metrics.json + results/leaf_confusion_matrix.png
"""
import argparse
import json
import os
import random
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = 224
EXTS = (".jpg", ".jpeg", ".png")


def list_images(data_dir):
    classes = sorted(d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d)))
    items = []
    for ci, c in enumerate(classes):
        for f in sorted(os.listdir(os.path.join(data_dir, c))):
            if f.lower().endswith(EXTS):
                items.append((os.path.join(data_dir, c, f), ci, f))
    return classes, items


def grouped_split(items, data_dir, seed=42, frac=(0.70, 0.15, 0.15)):
    """70/15/15 split by leaf_id group (falls back to filename)."""
    meta_path = os.path.join(data_dir, "metadata.csv")
    group_of = {}
    if os.path.exists(meta_path):
        import csv
        with open(meta_path) as f:
            for row in csv.DictReader(f):
                group_of[row["filename"]] = row.get("leaf_id") or row["filename"]
    else:
        print("WARNING: no metadata.csv - splitting by file; same-leaf leakage possible")
    groups = defaultdict(list)
    for path, label, fname in items:
        groups[(label, group_of.get(fname, fname))].append((path, label))
    # Split per class so every split keeps the class balance.
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    by_class = defaultdict(list)
    for (label, g), members in groups.items():
        by_class[label].append(members)
    for label, glist in by_class.items():
        rng.shuffle(glist)
        n = len(glist)
        n_tr, n_va = int(n * frac[0]), int(n * frac[1])
        for i, members in enumerate(glist):
            key = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
            splits[key] += members
    return splits


def make_ds(tf, pairs, batch, training):
    paths = [p for p, _ in pairs]
    labels = [l for _, l in pairs]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=42)

    def load(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(img, (IMG, IMG))
        return img, label
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)


def build_model(tf, n_classes, alpha=1.0):
    # Mild, realistic augmentation only (guide section 5).
    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomBrightness(0.1, value_range=(0, 255)),
    ], name="augmentation")
    base = tf.keras.applications.MobileNetV2(input_shape=(IMG, IMG, 3), include_top=False,
                                             weights="imagenet", alpha=alpha)
    base.trainable = False
    inp = tf.keras.Input((IMG, IMG, 3))          # raw 0-255 pixels
    x = aug(inp)
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(x)   # MobileNetV2 preprocessing
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    out = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out), base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "leaf_images"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--fine-tune-epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--img", type=int, default=224, help="96 for ESP32 TinyML")
    ap.add_argument("--alpha", type=float, default=1.0, help="0.35 for ESP32 TinyML")
    a = ap.parse_args()
    global IMG
    IMG = a.img

    import tensorflow as tf
    from sklearn.metrics import classification_report, confusion_matrix

    classes, items = list_images(a.data)
    splits = grouped_split(items, a.data)
    print("classes:", classes, {k: len(v) for k, v in splits.items()})
    train = make_ds(tf, splits["train"], a.batch, True)
    val = make_ds(tf, splits["val"], a.batch, False)
    test = make_ds(tf, splits["test"], a.batch, False)

    # Class weights in case classes are unbalanced.
    counts = np.bincount([l for _, l in splits["train"]], minlength=len(classes))
    cw = {i: len(splits["train"]) / (len(classes) * max(1, c)) for i, c in enumerate(counts)}

    model, base = build_model(tf, len(classes), a.alpha)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cb = [tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)]
    model.fit(train, validation_data=val, epochs=a.epochs, class_weight=cw, callbacks=cb)

    if a.fine_tune_epochs > 0:   # unfreeze top ~30 layers, low LR
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(train, validation_data=val, epochs=a.fine_tune_epochs,
                  class_weight=cw, callbacks=cb)

    # ---- Evaluation on unseen test set (guide section 7) ----
    y_true = np.concatenate([y.numpy() for _, y in test])
    y_prob = model.predict(test)
    y_pred = y_prob.argmax(1)
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True, digits=3)
    cm = confusion_matrix(y_true, y_pred)
    print(classification_report(y_true, y_pred, target_names=classes, digits=3))
    print(cm)

    out = os.path.join(ROOT, "models", "leaf_classifier")
    res = os.path.join(ROOT, "results")
    os.makedirs(out, exist_ok=True)
    os.makedirs(res, exist_ok=True)
    model.save(os.path.join(out, "leaf_model.keras"))
    with open(os.path.join(out, "classes.json"), "w") as f:
        json.dump(classes, f)
    with open(os.path.join(res, "leaf_metrics.json"), "w") as f:
        json.dump({"report": report, "confusion_matrix": cm.tolist(), "classes": classes}, f, indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        from sklearn.metrics import ConfusionMatrixDisplay
        ConfusionMatrixDisplay(cm, display_labels=classes).plot(cmap="Greens")
        import matplotlib.pyplot as plt
        plt.title("Leaf classifier - test set")
        plt.savefig(os.path.join(res, "leaf_confusion_matrix.png"), dpi=150, bbox_inches="tight")
    except ImportError:
        pass

    # ---- TFLite conversion (guide section 14) ----
    # Inference-only copy without augmentation layers.
    infer = tf.keras.Model(model.input, model.output)
    conv = tf.lite.TFLiteConverter.from_keras_model(infer)
    open(os.path.join(out, "leaf_float.tflite"), "wb").write(conv.convert())

    def rep_data():   # ~100 real training images calibrate the int8 ranges
        for img, _ in make_ds(tf, splits["train"][:100], 1, False):
            yield [tf.cast(img, tf.float32)]
    conv = tf.lite.TFLiteConverter.from_keras_model(infer)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_data
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    int8 = conv.convert()
    open(os.path.join(out, "leaf_int8.tflite"), "wb").write(int8)
    print(f"int8 model: {len(int8) / 1024:.0f} KB")

    # Check int8 accuracy vs float on the test set - report both.
    interp = tf.lite.Interpreter(model_content=int8)
    interp.allocate_tensors()
    i_det, o_det = interp.get_input_details()[0], interp.get_output_details()[0]
    s_in, z_in = i_det["quantization"]
    correct = total = 0
    for img, y in make_ds(tf, splits["test"], 1, False):
        q = np.clip(np.round(img.numpy() / s_in + z_in), -128, 127).astype(np.int8)
        interp.set_tensor(i_det["index"], q)
        interp.invoke()
        correct += int(interp.get_tensor(o_det["index"])[0].argmax() == int(y.numpy()[0]))
        total += 1
    print(f"float test acc {report['accuracy']:.3f} | int8 test acc {correct / total:.3f}")
    print("NOTE: a 224x224 MobileNetV2 (~2-3 MB int8) is too large for plain ESP32 RAM. "
          "For on-device TinyML retrain with --img 96 --alpha 0.35 (see README).")


if __name__ == "__main__":
    main()
