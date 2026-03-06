import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

def process_image(img_file):
    print(f'Received: {type(img_file)}')
    if img_file is None:
        return None
    try:
        # Check if type is string, list, or whatever new Gradio 6 returns
        if isinstance(img_file, str):
            path = img_file
        elif hasattr(img_file, 'name'):
            path = img_file.name
        elif isinstance(img_file, list) and len(img_file) > 0:
            if isinstance(img_file[0], str):
                path = img_file[0]
            elif hasattr(img_file[0], 'name'):
                path = img_file[0].name
        else:
            path = str(img_file)
            
        print(f'Path extracted: {path}')
        img = Image.open(path)
        fig, ax = plt.subplots()
        ax.imshow(img)
        return fig
    except Exception as e:
        print(f'Error: {e}')
        return None

with gr.Blocks() as demo:
    file_in = gr.File(file_types=['image'])
    out = gr.Plot()
    file_in.change(process_image, file_in, out)

demo.launch(server_port=7861)
