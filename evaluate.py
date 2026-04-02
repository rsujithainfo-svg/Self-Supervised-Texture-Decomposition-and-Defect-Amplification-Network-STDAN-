import torch
from sklearn.metrics import roc_auc_score
import numpy as np
import json

def evaluate_model(model, loader, device):
    model.eval()

    preds = []
    gts = []

    with torch.no_grad():
        for images in loader:
            images = images.to(device)

            output = model(images)

            preds.extend(output.cpu().numpy().flatten())
            gts.extend(images.cpu().numpy().flatten())

    auc = roc_auc_score(gts, preds)

    print("AUC Score:", auc)

    with open("outputs/metrics/results.json", "w") as f:
        json.dump({"AUC": float(auc)}, f)