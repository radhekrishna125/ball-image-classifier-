# Ball Image Classifier

A machine learning project that automatically classifies images of 5 different types of balls using deep learning (ResNet34 + fastai).

## Ball Types Supported
- ⚾ Baseball
- 🏏 Cricket Ball
- 🏐 Volleyball
- 🎱 Pool Ball
- 🎾 Tennis Ball

---

## Project Files

| File | Purpose |
|---|---|
| `ball_classifier.py` | Main script — trains, evaluates and saves the model |
| `download_images.py` | Downloads 150 images per class (750 total) automatically |
| `requirements.txt` | All required Python libraries |

---

## Project Structure

After setup your project will look like this:

```
my_ball_project/
│
├── baseball/                     ← 150 training images
├── cricket/                      ← 150 training images
├── volleyball/                   ← 150 training images
├── pool/                         ← 150 training images
├── tennis/                       ← 150 training images
│
├── ball_classifier.py
├── download_images.py
├── requirements.txt
│
├── ball_recognition_model.pkl    ← Saved model (after training)
├── confusion_matrix.png          ← Results chart (after training)
└── top_losses.png                ← Hard examples (after training)
```

---

## Installation

### Step 1 — Install Python Dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Download Training Images
```bash
python download_images.py
```
This will:
- Automatically create all 5 ball folders
- Download 150 images per class (750 total)
- Skip already downloaded images
- Delete any corrupt/broken images

### Step 3 — Train The Model
```bash
python ball_classifier.py
```
This will:
- Load all 750 images
- Split into 80% training / 20% validation
- Train ResNet34 model using transfer learning
- Show accuracy and confusion matrix
- Save model as `ball_recognition_model.pkl`

---

## Expected Results

| Images Per Class | Expected Accuracy |
|---|---|
| 100 images | 60 - 70% |
| 150 images | 70 - 80% |
| 200+ images | 80 - 90% |

---

## Output Files After Training

| File | Description |
|---|---|
| `ball_recognition_model.pkl` | Saved trained model |
| `confusion_matrix.png` | Shows correct vs wrong predictions |
| `top_losses.png` | Shows hardest images to classify |

---

## Requirements

- Python 3.8+
- Internet connection (for downloading images)
- 4GB+ RAM recommended
- GPU optional (speeds up training)



