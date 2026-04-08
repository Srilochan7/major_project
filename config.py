"""
Central configuration for the NeRF training and rendering pipeline.
All hyperparameters live here; other modules import values from this module only.
"""

import threading

import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

# Set by the Gradio "Stop Training" button; checked between batches in train.py
training_stop_event = threading.Event()

dataset_path = "data/lego"
image_width = 100
image_height = 100
near = 2.0
far = 6.0

# Sampling — keep low for CPU friendliness
num_samples_coarse = 64
num_samples_fine = 64

# Training
batch_size = 512  # number of rays per batch
learning_rate = 5e-4
num_epochs = 20
save_every = 2  # save checkpoint every N epochs
log_every = 100  # print loss every N iterations

# Positional encoding
pos_encode_dims = 10  # L for position (sin/cos frequencies)
dir_encode_dims = 4  # L for direction

# World coordinate scaling before positional encoding (scene-dependent)
pos_world_scale = 4.0

# Paths
checkpoint_dir = "checkpoints"
output_dir = "outputs"

# Ray chunk size for rendering / evaluation (CPU memory)
render_ray_chunk = 1024
