import os
import torch
import torch.optim as optim
from monai.losses import DiceLoss
from model import BrainTumor3DUNet
from dataset import create_dataloader

def train(data_dir, epochs=50, lr=1e-4, batch_size=2, device="cuda" if torch.cuda.is_available() else "cpu"):
    """
    Trains the 3D U-Net model.
    """
    print(f"Starting training on device: {device}")
    
    # Optional directory check
    if not os.path.exists(os.path.join(data_dir, "imagesTr")):
        print(f"Dataset directory {data_dir} not found. Please setup dataset.")
        return

    train_loader = create_dataloader(data_dir, batch_size=batch_size, train=True)
    if train_loader is None:
        return

    model = BrainTumor3DUNet(in_channels=1, out_channels=2).to(device)
    loss_function = DiceLoss(to_onehot_y=True, softmax=True)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Simple training loop
    best_loss = float('inf')
    
    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        model.train()
        epoch_loss = 0
        step = 0
        
        for batch_data in train_loader:
            step += 1
            inputs, labels = batch_data["image"].to(device), batch_data["label"].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            print(f"[{step}/{len(train_loader)}] Loss: {loss.item():.4f}")
            
        epoch_loss /= step
        print(f"Epoch {epoch + 1} Average Loss: {epoch_loss:.4f}")
        
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), "best_metric_model.pth")
            print("Saved new best model.")

if __name__ == "__main__":
    # Example starting point (user needs to point to real data later)
    train(data_dir="./dataset", epochs=10)
