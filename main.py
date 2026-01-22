import cv2
import romp
import numpy as np
import os
from fastapi import FastAPI, File, UploadFile
from PIL import Image # pip install Pillow
import io
import torch
from sympy.codegen.ast import none

from SMPL_Anthropometry.measure import MeasureBody
from SMPL_Anthropometry.measurement_definitions import STANDARD_LABELS

app = FastAPI()



def generate_3d_mesh_from_image(image_path, output_dir="romp_output"):
    # 1. Initialize ROMP model
    settings = romp.main.default_settings
    settings.mode = 'image'
    # Ensure mesh calculation is enabled
    settings.calc_smpl = True
    settings.render_mesh = True  # Can be useful for visualization during development
    romp_model = romp.ROMP(settings)

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # 2. Load the image in BGR format (as required by cv2)
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read image from {image_path}")
        return

    # 3. Process the image with the ROMP model
    # The output contains parameters, joints, and potentially mesh data
    outputs = romp_model(image)

    # 4. Extract mesh data and save
    # The outputs typically contain SMPL parameters (pose, shape, global_orient, etc.)
    # ROMP provides utilities to export the mesh directly. The method can vary slightly
    # depending on the exact version and setup, but usually involves a utility script
    # or a direct output from the model when configured correctly.

    # A common way is to use the provided export functions or set the output
    # options to save the mesh files (.obj, .glb, etc.) during inference.

    # Example of saving results (including mesh parameters) to a file
    results_path = os.path.join(output_dir, 'results.npz')
    np.savez(results_path, results=outputs)
    print(f"SMPL parameters and other results saved to {results_path}")
    loaded_results = np.load('romp_output/results.npz', allow_pickle=True)['results'][()]




    print(loaded_results.keys())
    measurer = MeasureBody('smpl')

    # 3. Load vertices into the measurer
    # Note: Vertices should be in a neutral (T-pose or A-pose) for best accuracy

    betas = loaded_results['smpl_betas']





    measurer.from_body_model(gender='neutral',shape=betas)


    

    # 4. Perform measurements
    # Get all available measurement names from the definition file
    measurement_names = measurer.all_possible_measurements
    measurer.measure(measurement_names)

    # 5. Label and retrieve results
    measurer.label_measurements(STANDARD_LABELS)
    measurements_dict = measurer.labeled_measurements


    # Print results (example: 'waist_circumference', 'arm_length')
    for name, value in measurements_dict.items():
        return f"{name}: {value:.2f} cm"
    return none
    # Example: Accessing a specific measurement

    # To directly export to standard 3D file format (e.g., .obj or .glb)
    # The ROMP library has specific scripts for this (e.g., in `export.md` documentation).
    # For a direct Python call, you would likely use internal library functions.
    # An example might look like:
    # romp_model.export_meshes(outputs, output_dir) # (This function name is illustrative)

    # A reliable method is to follow the command-line usage documentation to export to fbx/glb/bvh.
    # For programmatic export, you can examine the SMPL parameters in `outputs` and use an
    # external library (like Open3D or Pyrender) to construct and save the mesh.

@app.post("/body-measurement")
async def upload_image(file: UploadFile = File(...)):
    # Read the image file content
    image_bytes = await file.read()

    # Use Pillow to open the image from bytes
    image = Image.open(io.BytesIO(image_bytes))

    # Process the image (e.g., save it, resize, or analyze)
    # image.save(f"uploaded_{file.filename}") # Save to disk

    # Example: Get image format and size
    image_result = generate_3d_mesh_from_image(image)
    return image_result






