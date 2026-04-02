import torch
import torch.nn as nn
import torch.optim as optim

def train_model(model, loader, device, epochs=50):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    model.train()

    for epoch in range(epochs):
        total_loss = 0

        for images in loader:
            images = images.to(device)

            output = model(images)

            loss = criterion(output, images)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss = {total_loss:.4f}")

    torch.save(
        model.state_dict(),
        "outputs/checkpoints/stdan_model.pth"
    )