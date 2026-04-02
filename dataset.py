import os
import cv2
import torch
from torch.utils.data import Dataset

class FabricDataset(Dataset):
    def __init__(self, folder):
        self.folder = folder
        self.images = os.listdir(folder)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.folder, self.images[idx])

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (128, 128))
        img = img.astype("float32") / 255.0

        img = torch.tensor(img).unsqueeze(0)

        return img