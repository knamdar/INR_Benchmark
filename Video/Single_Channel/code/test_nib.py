import nibabel as nib
import os
files = os.listdir("/home/ernest/Desktop/Projects/INR/3D/Multi_Channel/data")
for f in files:
    if f.endswith(".nii.gz"):
        img = nib.load(os.path.join("/home/ernest/Desktop/Projects/INR/3D/Multi_Channel/data", f))
        print(f, img.shape)
