import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
import os
from pathlib import Path

from fastai.vision.all import (
    ImageDataLoaders, vision_learner, error_rate, accuracy,
    PILImage, ClassificationInterpretation, Resize, aug_transforms,
    get_image_files, RandomSplitter
)
from torchvision.models import resnet34

warnings.filterwarnings('ignore')

# CONFIGURATION

proj_path = '.'
p_path = Path(proj_path)

folders = ['baseball', 'cricket', 'volleyball', 'pool', 'tennis']

VALID_PCT   = 0.2   # 80/20 split
BATCH_SIZE  = 2    # Increase if you have more images
IMG_SIZE    = 128
EPOCHS      = 3     # More epochs for better accuracy
SEED        = 42



# STEP 1 — VERIFY DATA

def check_folders(folders, base_path):
    print("=" * 60)
    print("CHECKING DATASET")
    print("=" * 60)
    total = 0
    valid_folders = []
    for folder in folders:
        folder_path = base_path / folder
        if folder_path.exists():
            images = (
                list(folder_path.glob('*.jpg'))
                + list(folder_path.glob('*.jpeg'))
                + list(folder_path.glob('*.png'))
            )
            count = len(images)
            total += count
            print(f"  {folder:<15}: {count} images", end="")
            if count < 20:
                print(f"    WARNING: Very few images — recommended minimum is 100+")
            else:
                print()
            if count > 0:
                valid_folders.append(folder)
        else:
            print(f"  {folder:<15}:  Folder NOT found — skipping")

    print(f"\n  Total images : {total}")
    print(f"  Valid classes: {valid_folders}")
    return valid_folders



# STEP 2 — LOAD DATA

def load_data(base_path, valid_pct, batch_size, img_size, seed):
    print("\n" + "=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    # Aug transforms only for training; validation gets clean resize
    dls = ImageDataLoaders.from_folder(
        base_path,
        valid_pct=0.2,
        seed=42,
        bs=2,
        num_workers=0,           # Set to 4+ on Linux for speed
        item_tfms=Resize(128),
        batch_tfms=aug_transforms(
            mult=1.0,            # Standard augmentation strength
            do_flip=True,
            flip_vert=False,
            max_rotate=10.0,
            max_zoom=1.1,
            max_lighting=0.2,
            max_warp=0.2,
            p_affine=0.75,
            p_lighting=0.75,
        )
    )

    print(f"\n  Classes  : {dls.vocab}")
    print(f"  Train set: {len(dls.train_ds)} images")
    print(f"  Valid set: {len(dls.valid_ds)} images")
    return dls



# STEP 3 — TRAIN

def train_model(dls, epochs):
    print("\n" + "=" * 60)
    print("TRAINING MODEL")
    print("=" * 60)

    # ResNet-34 pretrained on ImageNet — good balance of speed/accuracy
    learn = vision_learner(dls, resnet34, metrics=[error_rate, accuracy])

    # --- Find the best learning rate ---
    print("\n  Finding optimal learning rate …")
    lr_result = learn.lr_find(suggest_funcs=(valley,))
    suggested_lr = learn.lr_find().valley
    safe_lr = min(float(suggested_lr), 1e-3)  # never exceed 1e-3
    print(f"  Suggested LR (valley): {suggested_lr:.2e}")

    # --- Fine-tune: freeze backbone → unfreeze → full training ---
    print(f"\n  Training for {epochs} epochs with LR={suggested_lr:.2e} …")
    learn.fine_tune(4, base_lr=1e-3, freeze_epochs=2)
    return learn


# STEP 4 — EVALUATE

def evaluate_model(learn):
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    # Get predictions and targets together
    preds, targs = learn.get_preds(with_decoded=False)
    # First, get the values from fastai (whatever your existing code is)
    vals = learn.validate()
    err = vals[1]  # or however you're getting these
    acc = 1 - err  # or however you're computing acc

    # Then convert AFTER assignment
    acc, err = float(acc), float(err)

    # Now safe to print
    print(f"\n  Validation Accuracy : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Validation Error    : {err:.4f}  ({err*100:.2f}%)")

    # Confusion matrix
    interp = ClassificationInterpretation.from_learner(learn)
    print("\n  Confusion Matrix:")
    interp.plot_confusion_matrix(figsize=(8, 8), dpi=90)
    cm_path = p_path / 'confusion_matrix.png'
    plt.savefig(str(cm_path), bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved confusion matrix → {cm_path}")

    # Top losses (hardest examples to classify)
    print("\n  Saving top-loss examples …")
    interp.plot_top_losses(9, figsize=(15, 10))
    tl_path = p_path / 'top_losses.png'
    plt.savefig(str(tl_path), bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved top losses     → {tl_path}")

    return float(acc)



# STEP 5 — PREDICT A SINGLE IMAGE

def predict_ball_type(learn, image_path):
    """
    Predict the ball type from a single image file.

    Args:
        learn      : Trained fastai learner
        image_path : Path to image (str or Path)

    Returns:
        (pred_class, confidence_float)
    """
    img = PILImage.create(str(image_path))
    pred_class, pred_idx, probs = learn.predict(img)
    confidence = float(probs[pred_idx])

    print(f"\n  Image     : {image_path}")
    print(f"  Predicted : {pred_class}")
    print(f"  Confidence: {confidence:.2%}")

    # Show all class probabilities
    print("  All probabilities:")
    for cls, prob in zip(learn.dls.vocab, probs):
        bar = "█" * int(prob * 30)
        print(f"    {cls:<15} {prob:.2%}  {bar}")

    return str(pred_class), confidence



# STEP 6 — SAVE MODEL

def save_model(learn, path):
    model_path = Path(path) / 'ball_recognition_model.pkl'
    learn.export(str(model_path))
    print(f"\n  ✓ Model saved → {model_path}")
    return model_path



# STEP 7 — LOAD & USE SAVED MODEL

def load_and_predict(model_path, image_path):
    """Load a saved model and make a prediction."""
    from fastai.vision.all import load_learner
    learn = load_learner(str(model_path))
    return predict_ball_type(learn, image_path)



# MAIN

def main():
    # Need to import valley here (fastai utility)
    from fastai.callback.schedule import valley

    # 1. Check dataset
    valid_classes = check_folders(folders, p_path)
    if len(valid_classes) < 2:
        print("\n Need at least 2 classes with images to train. Exiting.")
        return

    # 2. Load data
    dls = load_data(p_path, VALID_PCT, BATCH_SIZE, IMG_SIZE, SEED)

    # 3. Train
    learn = train_model(dls, EPOCHS)

    # 4. Evaluate
    val_acc = evaluate_model(learn)

    # 5. Test with sample images from each class
    print("\n" + "=" * 60)
    print("SAMPLE PREDICTIONS")
    print("=" * 60)
    for folder in folders:
        folder_path = p_path / folder
        images = list(folder_path.glob('*.jpg')) + list(folder_path.glob('*.jpeg')) + list(folder_path.glob('*.png'))
        if images:
            try:
                predict_ball_type(learn, images[0])
            except Exception as e:
                print(f"    Could not predict {images[0].name}: {e}")

    # 6. Save model
    print("\n" + "=" * 60)
    print("SAVING MODEL")
    print("=" * 60)
    save_model(learn, proj_path)

    print("\n" + "=" * 60)
    print(f" DONE!  Final validation accuracy: {val_acc*100:.2f}%")
    print("=" * 60)


if __name__ == '__main__':
    # valley must be importable at top level for lr_find
    from fastai.callback.schedule import valley
    main()