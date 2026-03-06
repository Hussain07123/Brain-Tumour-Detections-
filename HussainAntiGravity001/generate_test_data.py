import numpy as np
import nibabel as nib
import os

def generate_dummy_nifti():
    """Generates a fake 3D brain MRI and saves it to a test.nii.gz file."""
    # Create a simple 3D shape (e.g., 64x128x128 representing DepthxHeightxWidth)
    # Background is ~0, Brain is ~100
    volume = np.zeros((64, 128, 128), dtype=np.float32)
    
    # Add a sphere to simulate the "brain"
    for z in range(64):
        for y in range(128):
            for x in range(128):
                if ((z-32)/32)**2 + ((y-64)/64)**2 + ((x-64)/64)**2 < 1.0:
                    volume[z, y, x] = 100.0 + np.random.normal(0, 10)
                    
    # Add a smaller, intense sphere to simulate a "tumor"
    for z in range(20, 44):
        for y in range(50, 80):
            for x in range(50, 80):
                if ((z-32)/12)**2 + ((y-65)/15)**2 + ((x-65)/15)**2 < 1.0:
                    volume[z, y, x] = 180.0 + np.random.normal(0, 5)

    # Note: Monai processes data in channel, depth, height, width OR height, width, depth depending on conventions. 
    # Nifti usually stores as HWD or similar. We will create a standard affine.
    img = nib.Nifti1Image(volume, affine=np.eye(4))
    nib.save(img, "test_scan.nii.gz")
    print("Created 'test_scan.nii.gz' successfully for testing.")

if __name__ == "__main__":
    generate_dummy_nifti()
