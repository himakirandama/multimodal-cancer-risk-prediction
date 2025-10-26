import os
import re
import hashlib
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from collections import defaultdict

import tensorflow as tf
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.layers import (Input, Dense, Dropout, BatchNormalization,
                                     Concatenate, GlobalAveragePooling2D)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.resnet50 import preprocess_input

from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = SCRIPT_DIR / "Data"
TRAIN_ROOT = DATA_ROOT / "train"
VALID_ROOT = DATA_ROOT / "valid"
FUSION_OUT = DATA_ROOT / "fusion_models"
FUSION_OUT.mkdir(exist_ok=True)

for p in [DATA_ROOT, TRAIN_ROOT, VALID_ROOT]:
    if not p.exists():
        raise FileNotFoundError(f"Missing folder: {p}")

print(f"Data root: {DATA_ROOT}")


IMG_SHAPE = (460, 460, 3)   
N_SPLITS = 5
BATCH_SIZE = 16
EPOCHS = 12
LR = 1e-4


ml_model_path = SCRIPT_DIR / "lung_cancer_ml_model.pkl"
cnn_model_path = SCRIPT_DIR / "chest_resnet50.keras"

ml_model = joblib.load(ml_model_path) if ml_model_path.exists() else None
cnn_model = load_model(cnn_model_path, compile=False)         
embedding_model = Model(inputs=cnn_model.input,
                        outputs=cnn_model.layers[-5].output)   

print(f"ML model: {'Loaded' if ml_model else 'Not used'}")
print(f"CNN loaded: {cnn_model_path.name}")


def build_df(root: Path) -> pd.DataFrame:
    rows = []
    for cls in root.iterdir():
        if not cls.is_dir(): continue
        label = 0 if cls.name.lower() == "normal" else 1
        for img in cls.rglob("*.*"):
            if img.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                rows.append({"path": str(img), "label": label, "class": cls.name})
    return pd.DataFrame(rows)

train_df = build_df(TRAIN_ROOT)
valid_df = build_df(VALID_ROOT)
print(f"Train images: {len(train_df)} | Valid images: {len(valid_df)}")


def get_hash(p):
    with open(p, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

train_df['hash'] = train_df['path'].apply(get_hash)
dups = train_df.duplicated('hash').sum()
print(f"Duplicates removed: {dups}")
train_df = train_df.drop_duplicates('hash').reset_index(drop=True)
train_df = train_df.drop(columns=['hash'])

def get_patient_id(p):
    name = Path(p).name
    m = re.search(r'\d+', name)
    return m.group(0) if m else name

train_df['patient'] = train_df['path'].apply(get_patient_id)
print(f"Unique patients: {train_df['patient'].nunique()}")


def load_preprocess(p):
    try:
        img = load_img(p, target_size=IMG_SHAPE[:2])
        arr = img_to_array(img)
        return preprocess_input(arr)
    except Exception as e:
        print(f"Error loading {p}: {e}")
        return None

imgs = [load_preprocess(p) for p in train_df['path']]
valid_idx = [i for i, a in enumerate(imgs) if a is not None]
imgs = [a for a in imgs if a is not None]

image_data = np.array(imgs)
train_df = train_df.iloc[valid_idx].reset_index(drop=True)
print(f"Successfully loaded {image_data.shape[0]} images")

CSV_PATH = DATA_ROOT / "survey_lung_cancer.csv"
use_tabular = False
tabular_input = None         

if CSV_PATH.exists():
    print(f"Loading CSV: {CSV_PATH}")
    df_csv = pd.read_csv(CSV_PATH).dropna()
    df_csv['LUNG_CANCER'] = df_csv['LUNG_CANCER'].str.strip().map({'YES':1, 'NO':0})
    df_csv['GENDER'] = df_csv['GENDER'].str.strip().map({'M':1, 'F':0, 'MALE':1, 'FEMALE':0})


    possible = ["image_filename", "filename", "image", "img", "file", "path", "Image", "FileName"]
    img_col = next((c for c in possible if c in df_csv.columns), None)

    if img_col:
        print(f"Found image column: '{img_col}'")
        df_csv["image_name"] = df_csv[img_col].apply(lambda x: Path(str(x)).name)
        df_csv["image_path"] = df_csv["image_name"].apply(lambda x: str(TRAIN_ROOT / x))

        merged = train_df.merge(df_csv, left_on="path", right_on="image_path", how="inner")
        if len(merged) > 0:
            print(f"Aligned {len(merged)} samples with clinical data")

            try:
                top_feats = pd.read_csv("models/top_features.csv").iloc[:, 0].tolist()
            except Exception:
                top_feats = [c for c in df_csv.columns if df_csv[c].dtype in ['int64', 'float64'] and c != 'LUNG_CANCER']

            X_tab_raw = merged[top_feats].values
            if ml_model is not None:
                probs = ml_model.predict_proba(X_tab_raw)[:, 1].reshape(-1, 1).astype(np.float32)
                tabular_input = probs

                # ---- keep only the aligned rows ----
                train_df = merged[['path', 'label', 'patient']].copy()
                train_df['label'] = merged['LUNG_CANCER'].values
                image_data = image_data[:len(probs)]
                use_tabular = True
                print(f"Multimodal mode enabled ({len(probs)} samples)")
            else:
                print("ML model missing → falling back to image-only")
        else:
            print("No overlapping filenames → image-only")
    else:
        print("No image-filename column in CSV → image-only")
else:
    print("CSV not found → image-only mode")

labels = train_df['label'].values
groups = train_df['patient'].values


def build_fusion():
    img_in = Input(shape=IMG_SHAPE, name="img_input")
    x = embedding_model(img_in)
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    img_emb = BatchNormalization()(x)

    if use_tabular:
        tab_in = Input(shape=(1,), name="tab_input")
        t = Dense(32, activation='relu')(tab_in)
        t = Dropout(0.3)(t)
        tab_emb = BatchNormalization()(t)
        fused = Concatenate()([img_emb, tab_emb])
        inputs = [img_in, tab_in]
    else:
        fused = img_emb
        inputs = img_in

    fused = Dense(128, activation='relu')(fused)
    fused = Dropout(0.3)(fused)
    fused = Dense(64, activation='relu')(fused)
    out = Dense(1, activation='sigmoid')(fused)

    model = Model(inputs, out)
    model.compile(Adam(LR), 'binary_crossentropy',
                  metrics=['accuracy', tf.keras.metrics.AUC(name='auc')])
    return model


gkf = GroupKFold(n_splits=N_SPLITS)
fold_metrics = []

print(f"\nStarting {N_SPLITS}-fold GroupKFold training...")
for fold, (tr_idx, val_idx) in enumerate(gkf.split(image_data, labels, groups), 1):
    print(f"\n{'='*15} FOLD {fold} {'='*15}")

    X_img_tr, X_img_val = image_data[tr_idx], image_data[val_idx]
    y_tr, y_val = labels[tr_idx], labels[val_idx]


    X_tab_tr = tabular_input[tr_idx] if use_tabular else None
    X_tab_val = tabular_input[val_idx] if use_tabular else None

    model = build_fusion()

    model.fit(
        [X_img_tr, X_tab_tr] if use_tabular else X_img_tr,
        y_tr,
        validation_data=([X_img_val, X_tab_val] if use_tabular else X_img_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1
    )

    prob = model.predict([X_img_val, X_tab_val] if use_tabular else X_img_val).ravel()
    acc = accuracy_score(y_val, (prob >= 0.5).astype(int))
    auc = roc_auc_score(y_val, prob)
    print(f"Fold {fold} → Acc: {acc:.4f} | AUC: {auc:.4f}")
    fold_metrics.append(auc)

    model.save(FUSION_OUT / f"fusion_model_fold{fold}.keras")


print("\n" + "="*60)
print(" " * 20 + "K-FOLD TRAINING COMPLETE")
print("="*60)
print(f"Mode: {'Multimodal' if use_tabular else 'Image-Only'}")
print(f"Mean AUC: {np.mean(fold_metrics):.4f} ± {np.std(fold_metrics):.4f}")
print("="*60)

print("\nEvaluating on hold-out valid/ set...")
X_valid = np.stack([load_preprocess(p) for p in valid_df['path']])
y_valid = valid_df['label'].values

best_model = load_model(FUSION_OUT / "fusion_model_fold1.keras", compile=False)
prob = best_model.predict(X_valid).ravel()
pred = (prob >= 0.5).astype(int)

print("HOLD-OUT VALIDATION")
print(classification_report(y_valid, pred))
print(f"Valid AUC: {roc_auc_score(y_valid, prob):.4f}")