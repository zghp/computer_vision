"""
Classify dog emotions (angry, happy, relaxed, sad) with CNN (Keras + TensorFlow).

Steps:
    1. split every class folder randomly into train (67%) and valid (33%)
    2. transfer learning: a CNN pretrained on ImageNet + a new 4-class head
    3. stage 1 trains only the new head, stage 2 fine-tunes the whole network
    4. evaluate on the validation set, save the plots, the confusion matrix and some wrong predictions

Usage:
    python dog_emotions.py --data "path/to/Dog Emotion"
    python dog_emotions.py --data "path/to/Dog Emotion" --predict my_dog.jpg   to ues the saved model
    python dog_emotions.py --download    to download the Kaggle dataset with kagglehub

The --data folder must contain the 4 class folders (angry/, happy/, relaxed/, sad/).
If poniting at a parent folder, the script looks for them inside.
"""
import argparse
import os
import random
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save the plots to files, no windows needed
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
SPLIT_DIR = HERE / "split"  # create train/ and valid/ here
MODEL_PATH = HERE / "best_dog_emotion_model.keras"

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
TRAIN_RATIO = 0.67  # 67% train, 33% validation
HEAD_EPOCHS = 8  # stage 1 where only the new classifier head learns
FINE_TUNE_EPOCHS = 20  # stage 2 wherr the whole network learns, with a small learning rate

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}


# ------------------------------- dataset ------------------------------------
def count_images(folder):
    return sum(1 for f in folder.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)


def find_class_root(root, n_classes=4):
    """walk down from root until finding a folder that has exactly n_classes subfolders with images"""
    for dirpath, dirnames, _files in os.walk(root):
        image_dirs = [d for d in dirnames if count_images(Path(dirpath) / d) > 0]
        if len(image_dirs) == n_classes:
            return Path(dirpath)
    raise FileNotFoundError(f"no folder with {n_classes} class folders found under {root}")


def download_dataset():
    """download the Kaggle dataset (pip install kagglehub)"""
    import kagglehub

    path = kagglehub.dataset_download("danielshanbalico/dog-emotion")
    print("Downloaded to:", path)
    return path


def copy_as_rgb_jpeg(src, dst_folder):
    """open with PIL, convert to RGB and save as jpg -> broken files are skipped and
    png/webp/cmyk images become something tensorflow can always read"""
    try:
        with Image.open(src) as img:
            img.convert("RGB").save(dst_folder / (src.stem + ".jpg"), "JPEG", quality=95)
        return True
    except Exception as e:
        print("  skipping unreadable file:", src.name, "-", e)
        return False


def split_train_valid(data_root):
    """for every class pick 67% at random for train/, the rest go to valid/"""
    if SPLIT_DIR.exists():
        shutil.rmtree(SPLIT_DIR)  # start clean every run

    class_names = sorted(p.name for p in data_root.iterdir() if p.is_dir() and count_images(p) > 0)
    print("Classes:", class_names)

    rng = random.Random(SEED)  # same split every time
    for class_name in class_names:
        all_images = sorted(f for f in (data_root / class_name).iterdir()
                            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
        n_train = int(TRAIN_RATIO * len(all_images))
        train_set = rng.sample(all_images, n_train)
        valid_set = sorted(set(all_images) - set(train_set))
        print(f"{class_name}: {len(all_images)} images -> {len(train_set)} train, {len(valid_set)} valid")

        for subset_name, subset in [("train", train_set), ("valid", valid_set)]:
            dst = SPLIT_DIR / subset_name / class_name
            dst.mkdir(parents=True, exist_ok=True)
            for f in subset:
                copy_as_rgb_jpeg(f, dst)


def load_datasets():
    train_ds = keras.utils.image_dataset_from_directory(
        SPLIT_DIR / "train", label_mode="categorical",
        image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, shuffle=True, seed=SEED)
    # shuffle=False so the predictions stay in the same order as the file names
    valid_ds = keras.utils.image_dataset_from_directory(
        SPLIT_DIR / "valid", label_mode="categorical",
        image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, shuffle=False)

    class_names = train_ds.class_names
    valid_files = valid_ds.file_paths
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    valid_ds = valid_ds.cache().prefetch(tf.data.AUTOTUNE)
    return train_ds, valid_ds, class_names, valid_files


# -------------------------------- model -------------------------------------
def build_model(num_classes):
    """augmentation -> ConvNeXtTiny pretrained on ImageNet -> dropout -> Dense(num_classes)
    ConvNeXt has the ImageNet preprocessing inside, so it gets raw 0-255 pixels"""
    augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomContrast(0.15),
    ], name="augmentation")  # only active during training

    base_model = keras.applications.ConvNeXtTiny(
        include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3), pooling="avg")
    base_model.trainable = False  # frozen for stage 1

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = augmentation(inputs)
    x = base_model(x, training=False)
    x = layers.Dropout(0.4)(x)
    # float32 output keeps mixed precision stable
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs), base_model


def train(model, base_model, train_ds, valid_ds):
    loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=0.1)

    print("\n--- stage 1: training only the new head ---")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss=loss_fn, metrics=["accuracy"])
    history_head = model.fit(train_ds, validation_data=valid_ds, epochs=HEAD_EPOCHS)

    print("\n--- stage 2: fine-tuning the whole network ---")
    base_model.trainable = True
    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=3e-5, decay_steps=FINE_TUNE_EPOCHS * len(train_ds), alpha=0.05)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr_schedule, weight_decay=0.05),
                  loss=loss_fn, metrics=["accuracy"])
    callbacks = [
        # only keep teh model with the best validation accuracy
        keras.callbacks.ModelCheckpoint(str(MODEL_PATH), monitor="val_accuracy", mode="max",
                                        save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=6,
                                      restore_best_weights=True),
    ]
    history_fine = model.fit(train_ds, validation_data=valid_ds, epochs=FINE_TUNE_EPOCHS,
                             callbacks=callbacks)

    # join the two histories for the plots
    return {k: history_head.history[k] + history_fine.history[k]
            for k in ["accuracy", "val_accuracy", "loss", "val_loss"]}


# ------------------------------ evaluation ----------------------------------
def plot_history(history):
    epochs = range(1, len(history["accuracy"]) + 1)
    plt.figure(figsize=(13, 4.5))
    for i, (metric, title) in enumerate([("accuracy", "Accuracy"), ("loss", "Loss")]):
        plt.subplot(1, 2, i + 1)
        plt.plot(epochs, history[metric], "b", label="Training " + metric)
        plt.plot(epochs, history["val_" + metric], "r", label="Validation " + metric)
        plt.axvline(HEAD_EPOCHS + 0.5, color="gray", linestyle="--", label="Start fine-tuning")
        plt.title("Training / validation " + title.lower())
        plt.xlabel("Epoch")
        plt.legend()
    plt.savefig(HERE / "training_curves.png", bbox_inches="tight")
    plt.close()


def predict_with_flip(model, images):
    """test-time augmentation: average the prediction of the image and of its mirror"""
    return (model.predict(images, verbose=0) + model.predict(images[:, :, ::-1, :], verbose=0)) / 2


def evaluate(model, valid_ds, class_names, valid_files):
    _loss, acc = model.evaluate(valid_ds, verbose=0)
    print(f"\nValidation accuracy (best model): {acc * 100:.2f}%")

    y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _x, y in valid_ds])
    predictions = np.concatenate([predict_with_flip(model, x.numpy()) for x, _y in valid_ds])
    y_pred = np.argmax(predictions, axis=1)
    print(f"Validation accuracy with flip TTA: {np.mean(y_pred == y_true) * 100:.2f}%\n")

    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues", values_format="d")
    plt.title("Confusion matrix (validation)")
    plt.savefig(HERE / "confusion_matrix.png", bbox_inches="tight")
    plt.close()

    save_wrong_predictions(predictions, y_true, y_pred, class_names, valid_files)


def save_wrong_predictions(predictions, y_true, y_pred, class_names, valid_files, n=6):
    """a grid with a few misclassified images and the probability for every class"""
    errors = np.where(y_pred != y_true)[0]
    print(f"Number of errors: {len(errors)} out of {len(y_true)} validation images")
    if len(errors) == 0:
        return
    chosen = random.Random(SEED).sample(list(errors), min(n, len(errors)))
    plt.figure(figsize=(15, 10))
    for k, i in enumerate(chosen):
        probs = "\n".join(f"{name}: {p:.3f}" for name, p in zip(class_names, predictions[i]))
        plt.subplot(2, 3, k + 1)
        plt.imshow(Image.open(valid_files[i]))
        plt.title(f"true: {class_names[y_true[i]]}, predicted: {class_names[y_pred[i]]}\n{probs}",
                  fontsize=8)
        plt.axis("off")
    plt.savefig(HERE / "wrong_predictions.png", bbox_inches="tight")
    plt.close()


def predict_image(path, class_names):
    """load the saved model and say which emotion the dog in a new photo has"""
    model = keras.models.load_model(MODEL_PATH)
    img = keras.utils.load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
    x = np.expand_dims(keras.utils.img_to_array(img), axis=0)
    probs = predict_with_flip(model, x)[0]
    for name, p in sorted(zip(class_names, probs), key=lambda t: -t[1]):
        print(f"{name}: {p:.3f}")
    print("->", class_names[int(np.argmax(probs))])


# --------------------------------- main -------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Dog emotion classification with a CNN")
    parser.add_argument("--data", help="folder with the 4 class folders (or a parent of it)")
    parser.add_argument("--download", action="store_true", help="download the dataset from Kaggle")
    parser.add_argument("--predict", help="image to classify with the already trained model")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    if args.download:
        args.data = download_dataset()
    if not args.data:
        parser.error("give --data <folder> or --download")
    data_root = find_class_root(args.data)
    print("Class folders found in:", data_root)

    if args.predict:
        class_names = sorted(p.name for p in data_root.iterdir() if p.is_dir() and count_images(p) > 0)
        predict_image(args.predict, class_names)
        return

    gpus = tf.config.list_physical_devices("GPU")
    print("GPU:", gpus or "none, training will be slow")
    if gpus:
        keras.mixed_precision.set_global_policy("mixed_float16")  # ~2x faster on GPU

    split_train_valid(data_root)
    train_ds, valid_ds, class_names, valid_files = load_datasets()

    model, base_model = build_model(len(class_names))
    model.summary()
    history = train(model, base_model, train_ds, valid_ds)
    plot_history(history)

    best_model = keras.models.load_model(MODEL_PATH)
    evaluate(best_model, valid_ds, class_names, valid_files)
    print("\nSaved: training_curves.png, confusion_matrix.png, wrong_predictions.png,",
          MODEL_PATH.name)


if __name__ == "__main__":
    main()
