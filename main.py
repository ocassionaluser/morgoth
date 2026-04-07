import base64
import subprocess
import tempfile
import os
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
import torch
from batch_face import LandmarkPredictor, RetinaFace
from fastapi import FastAPI, HTTPException

torch.hub.set_dir("./models")

has_gpu = False
try:
    subprocess.check_output("nvidia-smi")
    print("Nvidia GPU detected!")
    has_gpu = True
except (
    Exception
):  # this command not being found can raise quite a few different errors depending on the configuration
    print("No Nvidia GPU in system!")
    has_gpu = False

predictor = LandmarkPredictor(gpu_id=0 if has_gpu else -1)
detector = RetinaFace(gpu_id=0 if has_gpu else -1, fp16=True)


@dataclass(frozen=True)
class Point:
    x: float
    y: float


@dataclass(frozen=True)
class Face:
    box: tuple[Point, Point]
    left_eye: Point
    right_eye: Point
    nose: Point
    left_mouth: Point
    right_mouth: Point
    confidence: float
    landmarks: Optional[List[Point]]


app = FastAPI()


@dataclass(frozen=True)
class FindFacesRequest:
    # Base64 encoded image. If not provided, image_path must be provided.
    image: Optional[str] = None
    # Path to image. If not provided, image must be provided.
    image_path: Optional[str] = None
    # Optional filename for the image
    filename: Optional[str] = None
    # Include facial landmarks in response
    include_landmarks: Optional[bool] = False
    # Number of pixels to add to all 4 sides of the cropped image
    offset: Optional[int] = 0


@dataclass(frozen=True)
class FaceResult:
    image_base64: str
    face: Face
    face_index: int


@dataclass(frozen=True)
class FindFacesResponse:
    filename: str
    results: List[FaceResult]


@dataclass(frozen=True)
class EmbedFacesRequest:
    # Base64 encoded image. If not provided, image_path must be provided.
    image: Optional[str] = None
    # Path to image. If not provided, image must be provided.
    image_path: Optional[str] = None
    # Optional filename for the image
    filename: Optional[str] = None
    # Embedding model to use (default: VGGFace)
    model_name: Optional[str] = "VGGFace"
    # Number of pixels to add to all 4 sides of the cropped image
    offset: Optional[int] = 0


@dataclass(frozen=True)
class FaceEmbedding:
    face: Face
    face_index: int
    embedding: List[float]
    image_base64: str


@dataclass(frozen=True)
class EmbedFacesResponse:
    filename: str
    model_name: str
    results: List[FaceEmbedding]


@app.post("/find_faces", response_model=FindFacesResponse)
async def find_faces(request: FindFacesRequest):
    if request.image is None and request.image_path is None:
        raise HTTPException(
            status_code=400, detail="Either image or image_path must be provided."
        )

    if request.image is not None and request.image_path is not None:
        raise HTTPException(
            status_code=400,
            detail="Only one of image or image_path must be provided.",
        )

    if request.image is not None:
        image = cv2.imdecode(
            np.frombuffer(base64.b64decode(request.image), np.uint8), cv2.IMREAD_COLOR
        )
        filename = request.filename if request.filename else "image"
    else:
        image = cv2.imread(request.image_path)
        filename = request.filename if request.filename else request.image_path.split("\\")[-1]

    faces = detector([image], return_dict=True, batch_size=1)[0]

    if request.include_landmarks:
        landmark_results = predictor(
            [[[face["box"]] for face in faces]],
            [image],
            from_fd=True
        )[0]
    else:
        landmark_results = [None for _ in faces]

    results: List[FaceResult] = []
    for face_idx, (face, landmark) in enumerate(zip(faces, landmark_results)):
        if request.include_landmarks:
            l = [Point(float(x), float(y)) for x, y in landmark]
        else:
            l = None

        face_obj = Face(
            box=(
                Point(float(face["box"][0]), float(face["box"][1])),
                Point(float(face["box"][2]), float(face["box"][3])),
            ),
            left_eye=Point(float(face["kps"][0][0]), float(face["kps"][0][1])),
            right_eye=Point(float(face["kps"][1][0]), float(face["kps"][1][1])),
            nose=Point(float(face["kps"][2][0]), float(face["kps"][2][1])),
            left_mouth=Point(
                float(face["kps"][3][0]), float(face["kps"][3][1])
            ),
            right_mouth=Point(
                float(face["kps"][4][0]), float(face["kps"][4][1])
            ),
            confidence=float(face["score"]),
            landmarks=l,
        )
        
        # Crop image to bounding box coordinates
        x1, y1, x2, y2 = int(face["box"][0]), int(face["box"][1]), int(face["box"][2]), int(face["box"][3])
        
        # Apply offset if provided
        offset = request.offset or 0
        x1 = max(0, x1 - offset)
        y1 = max(0, y1 - offset)
        x2 = min(image.shape[1], x2 + offset)
        y2 = min(image.shape[0], y2 + offset)
        
        cropped_image = image[y1:y2, x1:x2]
        
        # Encode cropped image to base64
        _, buffer = cv2.imencode('.jpg', cropped_image)
        image_base64 = base64.b64encode(buffer).decode()
        
        results.append(FaceResult(
            image_base64=image_base64,
            face=face_obj,
            face_index=face_idx
        ))

    return FindFacesResponse(filename=filename, results=results)


@app.post("/embed_faces", response_model=EmbedFacesResponse)
async def embed_faces(request: EmbedFacesRequest):
    # Lazy load DeepFace to avoid TensorFlow import issues at startup
    print("Loading DeepFace model... This may take a moment.")
    from deepface import DeepFace
    
    if request.image is None and request.image_path is None:
        raise HTTPException(
            status_code=400, detail="Either image or image_path must be provided."
        )

    if request.image is not None and request.image_path is not None:
        raise HTTPException(
            status_code=400,
            detail="Only one of image or image_path must be provided.",
        )

    if request.image is not None:
        image = cv2.imdecode(
            np.frombuffer(base64.b64decode(request.image), np.uint8), cv2.IMREAD_COLOR
        )
        filename = request.filename if request.filename else "image"
    else:
        image = cv2.imread(request.image_path)
        filename = request.filename if request.filename else request.image_path.split("\\")[-1]

    faces = detector([image], return_dict=True, batch_size=1)[0]

    results: List[FaceEmbedding] = []
    for face_idx, face in enumerate(faces):
        # Crop image to bounding box coordinates
        x1, y1, x2, y2 = int(face["box"][0]), int(face["box"][1]), int(face["box"][2]), int(face["box"][3])
        
        # Apply offset if provided
        offset = request.offset or 0
        x1 = max(0, x1 - offset)
        y1 = max(0, y1 - offset)
        x2 = min(image.shape[1], x2 + offset)
        y2 = min(image.shape[0], y2 + offset)
        
        cropped_image = image[y1:y2, x1:x2]
        
        # Generate embedding using DeepFace
        # Save cropped image to temporary file since DeepFace expects file path
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            cv2.imwrite(tmp.name, cropped_image)
            tmp_path = tmp.name
        
        try:
            embedding_objs = DeepFace.represent(
                img_path=tmp_path,
                model_name=request.model_name or "VGGFace",
                enforce_detection=False
            )
            embedding = embedding_objs[0]["embedding"] if embedding_objs else []
        finally:
            # Clean up temporary file
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        
        # Encode cropped image to base64
        _, buffer = cv2.imencode('.jpg', cropped_image)
        image_base64 = base64.b64encode(buffer).decode()
        
        face_obj = Face(
            box=(
                Point(float(face["box"][0]), float(face["box"][1])),
                Point(float(face["box"][2]), float(face["box"][3])),
            ),
            left_eye=Point(float(face["kps"][0][0]), float(face["kps"][0][1])),
            right_eye=Point(float(face["kps"][1][0]), float(face["kps"][1][1])),
            nose=Point(float(face["kps"][2][0]), float(face["kps"][2][1])),
            left_mouth=Point(
                float(face["kps"][3][0]), float(face["kps"][3][1])
            ),
            right_mouth=Point(
                float(face["kps"][4][0]), float(face["kps"][4][1])
            ),
            confidence=float(face["score"]),
            landmarks=None,
        )
        
        results.append(FaceEmbedding(
            face=face_obj,
            face_index=face_idx,
            embedding=embedding,
            image_base64=image_base64
        ))

    return EmbedFacesResponse(filename=filename, model_name=request.model_name or "VGGFace", results=results)
