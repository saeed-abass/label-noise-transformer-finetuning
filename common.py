"""Shared code for the label-noise experiments: data, noise, training, evaluation, saving results."""
import os, json, time, random
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)
from transformers.utils import logging as hf_logging
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

hf_logging.set_verbosity_error()

# settings
MODEL       = "distilbert-base-uncased"
MAX_LEN     = 64
EPOCHS      = 4
LR          = 5e-5
BATCH       = 32
DEVICE      = "cuda"
NOISE_RATES = [0.0, 0.1, 0.2, 0.3, 0.4]
SEEDS       = [0, 1, 2]
RESULTS_DIR = "results"

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# data
ds = load_dataset("dair-ai/emotion")
CLASS_NAMES = ds["train"].features["label"].names
NUM_CLASSES = len(CLASS_NAMES)
y_train = np.array(ds["train"]["label"])
y_val   = np.array(ds["validation"]["label"])
y_test  = np.array(ds["test"]["label"])

tok = AutoTokenizer.from_pretrained(MODEL)

def encode(texts):
    enc = tok(list(texts), padding="max_length", truncation=True,
              max_length=MAX_LEN, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]

X = {split: encode(ds[split]["text"]) for split in ["train", "validation", "test"]}

# noise
def make_symmetric_noise(labels, rate, num_classes, seed):
    """Flip each label w.p. `rate` to a uniformly random *different* class. Returns (noisy, is_flipped)."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    u       = rng.random(len(labels))
    offsets = rng.integers(1, num_classes, size=len(labels))
    is_flipped = u < rate
    noisy = np.where(is_flipped, (labels + offsets) % num_classes, labels)
    return noisy, is_flipped

def noisy_labels(rate, seed):
    """Noisy train + noisy validation labels for one (rate, seed) setting. Test stays clean."""
    y_tr, flipped = make_symmetric_noise(y_train, rate, NUM_CLASSES, seed=seed)
    y_va, _       = make_symmetric_noise(y_val,   rate, NUM_CLASSES, seed=seed + 1000)
    return y_tr, flipped, y_va

# training & prediction
def make_loader(ids, mask, labels, bs, shuffle):
    data = TensorDataset(ids, mask, torch.as_tensor(labels, dtype=torch.long),
                         torch.arange(len(labels)))
    return DataLoader(data, batch_size=bs, shuffle=shuffle)

@torch.no_grad()
def predict_proba(model, ids, mask, bs=256):
    model.eval(); out = []
    for i in range(0, len(ids), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(input_ids=ids[i:i+bs].to(DEVICE),
                           attention_mask=mask[i:i+bs].to(DEVICE)).logits
        out.append(torch.softmax(logits.float(), dim=-1).cpu())
    return torch.cat(out).numpy()

def train(ids, mask, labels, seed, epochs=EPOCHS, lr=LR, bs=BATCH,
          label_smoothing=0.0, on_epoch_end=None):
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=NUM_CLASSES).to(DEVICE)
    loader = make_loader(ids, mask, labels, bs, shuffle=True)
    opt    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total  = epochs * len(loader)
    sched  = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler("cuda")
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    for ep in range(epochs):
        model.train()
        for b_ids, b_mask, b_y, _idx in loader:
            b_ids, b_mask, b_y = b_ids.to(DEVICE), b_mask.to(DEVICE), b_y.to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=b_ids, attention_mask=b_mask).logits
            loss = loss_fn(logits.float(), b_y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
        if on_epoch_end:
            on_epoch_end(ep, model)
    return model

# evaluation
def evaluate(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(NUM_CLASSES)), zero_division=0)
    return dict(acc=round(float(accuracy_score(y_true, y_pred)), 4),
                macro_f1=round(float(f.mean()), 4),
                per_class_precision=p.round(4).tolist(),
                per_class_recall=r.round(4).tolist(),
                per_class_f1=f.round(4).tolist(),
                confusion=confusion_matrix(y_true, y_pred,
                                           labels=list(range(NUM_CLASSES))).tolist())

# saving / resuming
def result_path(method, rate, seed):
    return os.path.join(RESULTS_DIR, method, f"rate{rate:.1f}_seed{seed}.json")

def is_done(method, rate, seed):
    return os.path.exists(result_path(method, rate, seed))

def save_result(method, rate, seed, result):
    path = result_path(method, rate, seed)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(dict(method=method, rate=rate, seed=seed, **result), f, indent=2)

def load_results(method):
    folder = os.path.join(RESULTS_DIR, method)
    if not os.path.isdir(folder):
        return []
    return [json.load(open(os.path.join(folder, fn)))
            for fn in sorted(os.listdir(folder)) if fn.endswith(".json")]

print(f"common.py loaded | {len(y_train)} train / {len(y_val)} val / {len(y_test)} test | "
      f"classes: {CLASS_NAMES}")
