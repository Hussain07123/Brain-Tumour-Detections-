import torch
import torch.nn as nn
from monai.networks.nets import UNet

class BrainTumor3DUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=2):
        """
        A 3D U-Net model using MONAI for brain tumor segmentation.
        in_channels: 1 for single modality MRI (e.g., T1 or FLAIR). 4 for multi-modal (T1, T1ce, T2, FLAIR).
        out_channels: 2 (Background, Tumor). Can be expanded for multi-class (e.g., necrosis, edema, enhancing tumor).
        """
        super().__init__()
        # We use a standard 3D U-Net provided by MONAI
        self.model = UNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=(16, 32, 64, 128, 256),
            strides=(2, 2, 2, 2),
            num_res_units=2,
            norm="batch",
        )

    def forward(self, x):
        return self.model(x)

if __name__ == "__main__":
    # Simple test to verify the model builds and accepts a 3D tensor
    print("Testing BrainTumor3DUNet initialization...")
    # Batch Size 1, Channel 1, Depth 32, Height 32, Width 32
    dummy_input = torch.randn(1, 1, 32, 32, 32)
    model = BrainTumor3DUNet(in_channels=1, out_channels=2)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print("Model ran successfully!")
