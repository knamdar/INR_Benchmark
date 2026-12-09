import os
import numpy as np
from PIL import Image
from medmnist import PathMNIST

# 1. Setup
data_flag = 'pathmnist'
size = 224
save_dir = "pathology_samples"
os.makedirs(save_dir, exist_ok=True)

# Load dataset (train split)
dataset = PathMNIST(split='train', size=size, download=True)

# 2. Find indices for each class
# Label 0: Normal | Label 1: Pneumonia
normal_indices = np.where(dataset.labels == 0)[0][:5]
abnormal_indices = np.where(dataset.labels == 1)[0][:5]

# Combine them into a list of tuples: (index, category_name)
target_samples = [(idx, "normal") for idx in normal_indices] + \
                 [(idx, "abnormal") for idx in abnormal_indices]

# 3. Process and Save
print(f"Saving images to '{save_dir}'...")

for idx, category in target_samples:
    img, _ = dataset[idx] # PIL Image
    
    # Create filename using the index as the Patient ID
    filename = f"patient_{idx:05d}_{category}.png"
    filepath = os.path.join(save_dir, filename)
    
    # Save image
    img.save(filepath)
    print(f"Saved: {filename}")

print("\nDone!")