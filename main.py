import torch
from torch.utils.data import DataLoader
from src.dataset import FabricDataset
from src.model import STDAN
from src.train import train_model
from src.evaluate import evaluate_model
import os

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs("outputs/checkpoints", exist_ok=True)
    os.makedirs("outputs/plots", exist_ok=True)
    os.makedirs("outputs/metrics", exist_ok=True)

    train_dataset = FabricDataset("data/train")
    test_dataset = FabricDataset("data/test")

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    model = STDAN().to(device)

    train_model(model, train_loader, device, epochs=50)
    evaluate_model(model, test_loader, device)

if __name__ == "__main__":
    main()