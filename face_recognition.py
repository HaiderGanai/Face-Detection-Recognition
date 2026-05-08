from fastapi import FastAPI
from fastapi.responses import JSONResponse
from insightface.app import FaceAnalysis
from PIL import Image
import numpy as np
import io
import httpx
import asyncio
from concurrent.futures import ThreadPoolExecutor

app = FastAPI()

# Lightweight InsightFace model pack: SCRFD-500MF (detection) + MobileFaceNet (recognition)
# Downloads ~30MB of models on first run to ~/.insightface/models/buffalo_sc/
face_app = FaceAnalysis(name='buffalo_sc', providers=['CPUExecutionProvider'])
face_app.prepare(ctx_id=-1, det_size=(640, 640))

SIMILARITY_THRESHOLD = 0.6

# Dedicated thread pool for ML inference — tune max_workers to your CPU core count.
# Keeps ML work off the async event loop without competing with I/O threads.
ML_EXECUTOR = ThreadPoolExecutor(max_workers=4)

# HTTP client with raised connection limits for concurrent multi-user usage
http_client = httpx.AsyncClient(
    timeout=10,
    limits=httpx.Limits(max_connections=100, max_keepalive_connections=20)
)


# -------------------
# Core ML Functions (run in ML_EXECUTOR, not default thread pool)
# -------------------

def _to_bgr(img: Image.Image) -> np.ndarray:
    return np.array(img)[:, :, ::-1].copy()


def _filter_main_faces(faces, min_ratio=0.2):
    if len(faces) <= 1:
        return faces
    areas = [(f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) for f in faces]
    max_area = max(areas)
    return [f for f, a in zip(faces, areas) if a >= max_area * min_ratio]


def detect_and_embed(img: Image.Image) -> dict:
    """
    Single combined ML pass per image:
      - Detects faces via SCRFD
      - Computes MobileFaceNet embedding if exactly one face found
    Returns a plain dict so it's safe to pass across thread boundaries.
    """
    faces = _filter_main_faces(face_app.get(_to_bgr(img)))

    if len(faces) == 0:
        return {"status": "no_face"}
    if len(faces) > 1:
        return {"status": "multiple_faces", "count": len(faces)}

    embedding = faces[0].normed_embedding
    return {"status": "ok", "embedding": embedding}


def detect_only(img: Image.Image) -> dict:
    """Lightweight check — only uses face count from detection."""
    faces = _filter_main_faces(face_app.get(_to_bgr(img)))
    count = len(faces)
    if count == 0:
        return {"status": "no_face", "count": 0}
    if count > 1:
        return {"status": "multiple_faces", "count": count}
    return {"status": "ok", "count": 1}


# -------------------
# Image Download (pure async I/O — stays on event loop)
# -------------------

async def download_image(url: str) -> Image.Image | None:
    """Download and decode image. Returns None on any failure."""
    try:
        response = await http_client.get(url)
        if response.status_code != 200:
            return None
        return Image.open(io.BytesIO(response.content)).convert("RGB")
    except Exception:
        return None


# -------------------
# Validation Pipelines
# -------------------

async def validate_image_urls_have_face(image_urls: list[str]) -> list[dict]:
    """
    Pipeline:
      1. Download all images concurrently (async I/O)
      2. Run detect+embed concurrently in ML thread pool
      3. Sequential same-person comparison (needs base embedding)
    """
    loop = asyncio.get_running_loop()

    # Step 1: Download all images concurrently
    images = await asyncio.gather(*[download_image(url) for url in image_urls])

    # Step 2: Detect + embed concurrently in ML thread pool
    async def process_image(img: Image.Image | None) -> dict:
        if img is None:
            return {"status": "download_failed"}
        return await loop.run_in_executor(ML_EXECUTOR, detect_and_embed, img)

    detect_results = await asyncio.gather(*[process_image(img) for img in images])

    # Step 3: Sequential same-person comparison
    base_embedding = None
    results = []

    for url, det in zip(image_urls, detect_results):
        status = det["status"]
        entry = {"url": url}

        if status == "download_failed":
            entry.update({"has_face": False, "is_same_person": None, "similarity": None,
                          "message": "Failed to download image"})
        elif status == "no_face":
            entry.update({"has_face": False, "is_same_person": None, "similarity": None,
                          "message": "No human face detected"})
        elif status == "multiple_faces":
            entry.update({"has_face": False, "is_same_person": None, "similarity": None,
                          "message": "Multiple faces detected; please upload a solo photo"})
        else:
            embedding = det["embedding"]
            entry["has_face"] = True
            if base_embedding is None:
                base_embedding = embedding
                entry.update({"is_same_person": True, "similarity": 1.0,
                               "message": "Face detected successfully (reference image)"})
            else:
                # Both embeddings are L2-normalized, so dot product = cosine similarity
                similarity = round(float(np.dot(base_embedding, embedding)), 3)
                entry["similarity"] = similarity
                if similarity >= SIMILARITY_THRESHOLD:
                    entry.update({"is_same_person": True,
                                  "message": f"Face matches reference (similarity: {similarity})"})
                else:
                    entry.update({"is_same_person": False,
                                  "message": f"Different person detected (similarity: {similarity}, threshold: {SIMILARITY_THRESHOLD})"})
                    print(f"Different person detected in image from URL: {url} (similarity: {similarity}, threshold: {SIMILARITY_THRESHOLD})")

        results.append(entry)

    return results


async def validate_solo_faces(image_urls: list[str]) -> list[dict]:
    """
    Lightweight pipeline — checks face count per image.
    All images processed concurrently.
    """
    loop = asyncio.get_running_loop()

    async def process(url: str) -> dict:
        img = await download_image(url)
        if img is None:
            print(f"Failed to download image from URL: {url}")
            return {"url": url, "has_face": False, "face_count": 0,
                    "message": "Failed to download image"}

        det = await loop.run_in_executor(ML_EXECUTOR, detect_only, img)
        status = det["status"]

        if status == "no_face":
            print(f"No face detected in image from URL: {url}")
            return {"url": url, "has_face": False, "face_count": 0,
                    "message": "No human face detected"}
        if status == "multiple_faces":
            print(f"Multiple faces detected in image from URL: {url}")
            return {"url": url, "has_face": False, "face_count": det["count"],
                    "message": "Multiple faces detected; please upload a solo photo"}
        return {"url": url, "has_face": True, "face_count": 1,
                "message": "Solo face detected successfully"}

    return list(await asyncio.gather(*[process(url) for url in image_urls]))


# -------------------
# Endpoints
# -------------------

@app.post("/upload-profiles")
async def upload_profiles(payload: dict):
    image_urls = payload.get("image_urls", [])
    print(f"Received request to validate {len(image_urls)} images for face recognition")
    print(f"Image URLs: {image_urls}")
    if not image_urls or not isinstance(image_urls, list):
        return JSONResponse({"error": "Field 'image_urls' must be a list of URLs"}, status_code=400)
    if len(image_urls) < 2:
        return JSONResponse(
            {"error": "Please provide at least 2 images for face recognition verification"},
            status_code=400
        )

    validation_results = await validate_image_urls_have_face(image_urls)

    mismatches = [r for r in validation_results if r.get("is_same_person") is False]
    if mismatches:
        return JSONResponse({
            "success": False,
            "error": "Not all images contain the same person",
            "results": validation_results,
            "mismatched_images": [r["url"] for r in mismatches]
        }, status_code=400)

    all_valid = all(
        r["has_face"] and r.get("is_same_person") is not False
        for r in validation_results
    )
    if not all_valid:
        return JSONResponse({
            "success": False,
            "error": "Some images failed validation",
            "results": validation_results
        }, status_code=400)

    return JSONResponse({
        "success": True,
        "message": "All images validated successfully - same person detected in all images",
        "results": validation_results
    })


@app.post("/validate-solo-faces")
async def validate_solo_faces_api(payload: dict):
    image_urls = payload.get("image_urls", [])
    print(f"Received request to validate {len(image_urls)} images for solo face detection")
    print(f"Image URLs: {image_urls}")
    if not image_urls or not isinstance(image_urls, list):
        return JSONResponse({"error": "Field 'image_urls' must be a list of URLs"}, status_code=400)

    validation_results = await validate_solo_faces(image_urls)

    all_valid = all(r["has_face"] and r["face_count"] == 1 for r in validation_results)
    if not all_valid:
        return JSONResponse({
            "success": False,
            "error": "Some images failed solo face validation",
            "results": validation_results
        }, status_code=400)

    return JSONResponse({
        "success": True,
        "message": "All images contain exactly one face",
        "results": validation_results
    })


@app.on_event("shutdown")
async def shutdown():
    await http_client.aclose()
    ML_EXECUTOR.shutdown(wait=False)
