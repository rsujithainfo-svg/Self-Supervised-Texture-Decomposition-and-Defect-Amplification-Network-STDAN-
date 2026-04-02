import matplotlib.pyplot as plt
import numpy as np

def save_loss_curve(losses, path):
    plt.figure(figsize=(8, 5))
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.grid(True)
    plt.savefig(path)
    plt.close()