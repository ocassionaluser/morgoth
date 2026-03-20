import requests
import base64
import json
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
    "http://localhost:8000/embed_faces",
    json={
        "image": img_base64,
        "filename": image_name,
        "model_name": "VGGFace2",
        "offset": 0
    },
)

result = response.json()
print(f"Filename: {result['filename']}")
print(f"Model: {result['model_name']}")
print(f"Found {len(result['results'])} faces")

# Save embeddings to JSON files
for item in result["results"]:
    face_index = item["face_index"]
    embedding = item["embedding"]
    face_info = item["face"]

    name_without_ext = "dogo"
    output_filename = f"{name_without_ext}_face_{face_index}_embedding.json"
    output_path = results_dir / output_filename

    embedding_data = {
        "face_index": face_index,
        "model_name": result["model_name"],
        "embedding": embedding,
        "face": {
            "box": {
                "top_left": {
                    "x": face_info["box"][0]["x"],
                    "y": face_info["box"][0]["y"]
                },
                "bottom_right": {
                    "x": face_info["box"][1]["x"],
                    "y": face_info["box"][1]["y"]
                }
            },
            "confidence": face_info["confidence"]
        }
    }

    with open(output_path, "w") as f:
        json.dump(embedding_data, f, indent=2)

    print(f"Saved: {output_path}")
    print(f"  - Face index: {face_index}")
    print(f"  - Confidence: {face_info['confidence']:.4f}")
    print(f"  - Embedding dimension: {len(embedding)}")
