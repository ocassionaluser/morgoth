import requests
import base64
import os
from pathlib import Path

results_dir = Path("results")
results_dir.mkdir(exist_ok=True)

# path to your image file
image_path = "C:\\Work\\morgoth\\tests\\sample\\dogo.jpg"
# image filename
image_name = "dogo.jpg"

with open(image_path, "rb") as img_file:
    img_base64 = base64.b64encode(img_file.read()).decode()

response = requests.post(
    "http://localhost:8000/find_faces",
    json={
        "image": img_base64,
        "filename": image_name,
        "include_landmarks": True,
        "offset": 0
    },
)

result = response.json()
print(f"Filename: {result['filename']}")
print(f"Found {len(result['results'])} faces")

# Save base64 images to files
for item in result["results"]:
    image_base64 = item["image_base64"]
    face_index = item["face_index"]

    name_without_ext = os.path.splitext(result["filename"])[0]
    output_filename = f"{name_without_ext}_face_{face_index}.jpg"
    output_path = results_dir / output_filename

    image_data = base64.b64decode(image_base64)
    with open(output_path, "wb") as f:
        f.write(image_data)

    print(f"Saved: {output_path}")

