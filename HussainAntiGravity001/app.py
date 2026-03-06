import os
import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
from inference import BrainTumorInference
from scipy.ndimage import zoom

# Initialize the inference engine globally
# It will load 'best_metric_model.pth' if found, else run with random weights.
inferer = BrainTumorInference()

def process_and_visualize(nifti_file, img_file, slice_idx):
    """
    Callback function when a user uploads a file or moves the slider.
    Since Gradio doesn't easily persist huge 3D volumes natively between slider 
    movements without recomputing, we extract the necessary 2D slice directly.
    """
    if nifti_file is None and img_file is None:
        return None

    # Determine which file to process based on what was uploaded last/exists
    # For gradio Image type it comes as a numpy array directly by default if not set otherwise.
    # To keep inference clean, we set type="filepath" in gr.Image to get a temporary path.
    if img_file is not None:
        file_path = img_file
    else:
        file_path = nifti_file if isinstance(nifti_file, str) else nifti_file.name
    
    # Run inference and get the full 3D volumes as numpy arrays.
    img_vol, pred_vol = inferer.predict(file_path)
    
    # Validation: Get total depth to constrain the slider
    depth = img_vol.shape[0]
    
    # If the user tries to slide past max depth, cap it
    if slice_idx >= depth:
        slice_idx = depth - 1
        
    # Extract the requested 2D axial slice
    img_slice = img_vol[slice_idx, :, :]
    pred_slice = pred_vol[slice_idx, :, :]
    
    # Generate visualization
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # Show brain slice in grayscale
    ax.imshow(img_slice, cmap="gray")
    
    # Overlay the predicted tumor mask
    # We create a masked array that is completely transparent where prediction is 0 
    # and red where prediction is 1.
    mask = np.ma.masked_where(pred_slice == 0, pred_slice)
    ax.imshow(mask, cmap="Reds", alpha=0.5)
    
    ax.set_title(f"Axial Slice: {slice_idx}/{depth - 1}")
    ax.axis("off")
    fig.tight_layout()
    
    return fig

def update_slice_max(nifti_file, img_file):
    if nifti_file is None and img_file is None:
        return gr.update(maximum=10, value=5)
    
    if img_file is not None:
         file_path = img_file
    else:
         file_path = nifti_file if isinstance(nifti_file, str) else nifti_file.name
         
    img_vol, _ = inferer.predict(file_path)
    depth = img_vol.shape[0]
    return gr.update(maximum=depth-1, value=depth//2)

# --- Gradio UI Layout ---
with gr.Blocks() as demo:
    gr.Markdown("# 🧠 3D AI Brain Tumor Detection System")
    gr.Markdown("""
    Upload a 3D MRI scan in NIfTI format (`.nii.gz`) OR a standard 2D image (`.jpg`, `.png`). 
    Our Deep Learning model (U-Net) will segment and detect the tumor. 
    Use the slider below to navigate through slices if you uploaded a 3D volume.
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(label="Upload 3D MRI Volume in NIfTI (*.gz, *.nii)", file_types=[".gz", ".nii"])
            img_input = gr.Image(label="OR Upload Standard 2D Image (*.png, *.jpg)", type="filepath")
            slice_slider = gr.Slider(minimum=0, maximum=100, step=1, value=50, label="Slice Index (Depth)")
            process_btn = gr.Button("Analyze Image/Slice", variant="primary")
            gr.Markdown("> *Note: The model runs natively and slices through the 3D spatial dimensions of the MRI.*")
            
        with gr.Column(scale=2):
            output_plot = gr.Plot(label="Analysis Result")
            
    # When file is uploaded, update slider max value based on the Z-axis depth
    file_input.upload(fn=update_slice_max, inputs=[file_input, img_input], outputs=slice_slider)
    img_input.upload(fn=update_slice_max, inputs=[file_input, img_input], outputs=slice_slider)
    
    # When button is clicked or slider changes, render the slice
    process_btn.click(fn=process_and_visualize, inputs=[file_input, img_input, slice_slider], outputs=output_plot)
    slice_slider.change(fn=process_and_visualize, inputs=[file_input, img_input, slice_slider], outputs=output_plot)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft(primary_hue="blue"))
