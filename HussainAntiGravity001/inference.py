import torch
from monai.inferers import sliding_window_inference
from monai.transforms import EnsureType
from model import BrainTumor3DUNet
from dataset import get_inference_transforms
import numpy as np
from PIL import Image
import nibabel as nib
import tempfile
import os

class BrainTumorInference:
    def __init__(self, model_path="best_metric_model.pth", device=None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        self.model = BrainTumor3DUNet(in_channels=1, out_channels=2).to(self.device)
        self.model.eval()
        
        # Try loading state dict. If not found, run with randomly initialized weights for demo purposes.
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"Successfully loaded model from {model_path}")
        except FileNotFoundError:
            print(f"Warning: Model weights {model_path} not found. Using randomly initialized generic model for demonstration.")
            
        self.inference_transforms = get_inference_transforms()
        
    def predict(self, file_path):
        """
        Runs sliding window inference on a 3D NIfTI image or a 2D standard image.
        Returns: 
           image_np (3D numpy array): The original image processed
           prediction_np (3D numpy array): The predicted mask (class 1)
        """
        
        # If it's a 2D image (.jpg, .png), we convert it to a fake 3D Nifti with depth=1 for the model
        file_ext = os.path.splitext(file_path)[1].lower()
        temp_nifti_path = None
        
        if file_ext in ['.jpg', '.jpeg', '.png']:
            img_2d = Image.open(file_path).convert('L') # Convert to grayscale
            img_np = np.array(img_2d).astype(np.float32)
            # Expand to 3D: (Depth, Height, Width) -> (1, H, W)
            # And transpose because NIfTI typically expects (H, W, D) format
            img_3d = np.transpose(np.expand_dims(img_np, axis=0), (1, 2, 0))
            
            nifti_img = nib.Nifti1Image(img_3d, affine=np.eye(4))
            temp_nifti_path = tempfile.mktemp(suffix='.nii.gz')
            nib.save(nifti_img, temp_nifti_path)
            
            # Repoint path to temp file for the rest of pipeline
            file_path_to_process = temp_nifti_path
        else:
            file_path_to_process = file_path
            
        # Read and prepare data dict
        data_dict = {"image": file_path_to_process}
        
        # Apply transforms
        processed_data = self.inference_transforms(data_dict)
        # Add batch dim
        input_tensor = processed_data["image"].unsqueeze(0).to(self.device)

        with torch.no_grad():
            # Sliding window inference is necessary for large 3D medical images
            roi_size = (96, 96, 96)
            sw_batch_size = 4
            val_outputs = sliding_window_inference(
                input_tensor, roi_size, sw_batch_size, self.model
            )
            val_outputs = EnsureType()(val_outputs)
            
            # Convert logits to class predictions via argmax over channel dim (0: bg, 1: tumor)
            prediction = torch.argmax(val_outputs, dim=1).squeeze(0) # Remove batch dim
            prediction_np = prediction.cpu().numpy()
            
            # Get original processed image for visualization
            image_np = input_tensor.squeeze(0).squeeze(0).cpu().numpy()
            
            # Clean up temp file if generated
            if temp_nifti_path is not None and os.path.exists(temp_nifti_path):
                os.remove(temp_nifti_path)
                
            return image_np, prediction_np
