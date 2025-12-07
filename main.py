"""
AI Photo Restore Backend - FastAPI Server (Render Ready Version)
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import replicate
import os
from dotenv import load_dotenv
from PIL import Image
from rembg import remove
import requests
import uuid
from pathlib import Path
import shutil

load_dotenv()

app = FastAPI(title="AI Photo Restore API", version="2.0")

# ----------------------- CORS -----------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------- DIRECTORIES -----------------------
BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "static"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Serve static files (Render requirement)
app.mount("/static", StaticFiles(directory=OUTPUT_DIR), name="static")

# ----------------------- HELPERS -----------------------

def save_upload_file(upload_file: UploadFile) -> Path:
    file_id = uuid.uuid4().hex
    ext = upload_file.filename.split(".")[-1]
    file_path = UPLOAD_DIR / f"{file_id}.{ext}"

    with file_path.open("wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)

    return file_path


def download_image(url: str, output_path: Path):
    r = requests.get(url)
    with open(output_path, "wb") as f:
        f.write(r.content)


def replicate_result_to_url(result):
    """
    Replicate API returns list -> ["https://xxx"]
    ensure it's always a string
    """
    if isinstance(result, list):
        return result[0]
    return result


# ----------------------- ROUTES -----------------------

@app.get("/")
async def root():
    return {
        "status": "running",
        "message": "Backend Active 🚀",
        "static_test": "/static/test.jpg"
    }


@app.post("/enhance")
async def enhance_photo(file: UploadFile = File(...)):
    try:
        input_path = save_upload_file(file)

        output = replicate.run(
            "tencentarc/gfpgan:9283608c...",
            input={
                "img": open(input_path, "rb"),
                "version": "v1.4",
                "scale": 2
            }
        )

        output_url = replicate_result_to_url(output)

        output_filename = f"enhanced_{input_path.stem}.png"
        output_path = OUTPUT_DIR / output_filename

        download_image(output_url, output_path)

        input_path.unlink()

        return {
            "url": f"/static/{output_filename}"
        }

    except Exception as e:
        raise HTTPException(500, f"Enhancement failed: {e}")


@app.post("/restore-old")
async def restore_old_photo(file: UploadFile = File(...)):
    try:
        input_path = save_upload_file(file)

        output = replicate.run(
            "microsoft/bringing-old-photos-back-to-life:c75db8...",
            input={
                "image": open(input_path, "rb"),
                "HR": False,
                "with_scratch": True
            }
        )

        output_url = replicate_result_to_url(output)
        output_filename = f"restored_{input_path.stem}.png"
        output_path = OUTPUT_DIR / output_filename

        download_image(output_url, output_path)
        input_path.unlink()

        return {"url": f"/static/{output_filename}"}

    except Exception as e:
        raise HTTPException(500, f"Old restoration failed: {e}")


@app.post("/remove-bg")
async def remove_bg(file: UploadFile = File(...)):
    try:
        input_path = save_upload_file(file)

        img = Image.open(input_path)
        result = remove(img)

        output_filename = f"bg_removed_{input_path.stem}.png"
        output_path = OUTPUT_DIR / output_filename

        result.save(output_path)
        input_path.unlink()

        return {"url": f"/static/{output_filename}"}

    except Exception as e:
        raise HTTPException(500, f"BG Removal failed: {e}")


@app.post("/upscale")
async def upscale_photo(file: UploadFile = File(...)):
    try:
        input_path = save_upload_file(file)

        output = replicate.run(
            "nightmareai/real-esrgan:42fed1c...",
            input={
                "image": open(input_path, "rb"),
                "scale": 4,
                "face_enhance": True
            }
        )

        output_url = replicate_result_to_url(output)
        output_filename = f"upscaled_{input_path.stem}.png"
        output_path = OUTPUT_DIR / output_filename

        download_image(output_url, output_path)
        input_path.unlink()

        return {"url": f"/static/{output_filename}"}

    except Exception as e:
        raise HTTPException(500, f"Upscale failed: {e}")
