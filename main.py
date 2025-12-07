"""
AI Photo Restore Backend - FastAPI Server
Free Models: Replicate API + Rembg
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import replicate
import os
from dotenv import load_dotenv
import requests
from PIL import Image
import io
import base64
from pathlib import Path
import uuid
import shutil

# Load environment variables
load_dotenv()

# Initialize FastAPI
app = FastAPI(title="AI Photo Restore API", version="1.0")

# CORS setup (React Native se connect hone ke liye)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directories setup
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# Replicate API token
REPLICATE_API_TOKEN = os.getenv("REPLICATE_API_TOKEN")
if not REPLICATE_API_TOKEN:
    print("⚠️ WARNING: REPLICATE_API_TOKEN not found in .env file")

# Set Replicate token
os.environ["REPLICATE_API_TOKEN"] = REPLICATE_API_TOKEN or ""


def save_upload_file(upload_file: UploadFile) -> Path:
    """Save uploaded file temporarily"""
    file_id = str(uuid.uuid4())
    file_extension = upload_file.filename.split(".")[-1]
    file_path = UPLOAD_DIR / f"{file_id}.{file_extension}"
    
    with file_path.open("wb") as buffer:
        shutil.copyfileobj(upload_file.file, buffer)
    
    return file_path


def download_image(url: str, output_path: Path):
    """Download image from URL"""
    response = requests.get(url)
    with output_path.open("wb") as f:
        f.write(response.content)


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "running",
        "message": "AI Photo Restore API is running! 🚀",
        "endpoints": {
            "enhance": "/enhance",
            "restore": "/restore-old",
            "remove-bg": "/remove-bg",
            "upscale": "/upscale"
        }
    }


@app.post("/enhance")
async def enhance_photo(file: UploadFile = File(...)):
    """
    Enhance photo quality using GFPGAN
    Free Model: tencentarc/gfpgan
    """
    try:
        # Save uploaded file
        input_path = save_upload_file(file)
        
        # Run GFPGAN model on Replicate
        print(f"🔄 Enhancing photo: {input_path.name}")
        
        output = replicate.run(
            "tencentarc/gfpgan:9283608cc6b7be6b65a8e44983db012355fde4132009bf99d976b2f0896856a3",
            input={
                "img": open(input_path, "rb"),
                "version": "v1.4",
                "scale": 2
            }
        )
        
        # Download result
        output_filename = f"enhanced_{input_path.stem}.png"
        output_path = OUTPUT_DIR / output_filename
        download_image(output, output_path)
        
        # Cleanup
        input_path.unlink()
        
        print(f"✅ Enhanced photo saved: {output_filename}")
        
        return FileResponse(
            output_path,
            media_type="image/png",
            filename=output_filename
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enhancement failed: {str(e)}")


@app.post("/restore-old")
async def restore_old_photo(file: UploadFile = File(...)):
    """
    Restore old/damaged photos
    Free Model: microsoft/bringing-old-photos-back-to-life
    """
    try:
        # Save uploaded file
        input_path = save_upload_file(file)
        
        print(f"🔄 Restoring old photo: {input_path.name}")
        
        output = replicate.run(
            "microsoft/bringing-old-photos-back-to-life:c75db81db6cbd809d93cc3b7e7a088a351a3349c9fa02b6d393e35e0d51ba799",
            input={
                "image": open(input_path, "rb"),
                "HR": False,  # Set True for higher resolution (slower)
                "with_scratch": True
            }
        )
        
        # Download result
        output_filename = f"restored_{input_path.stem}.png"
        output_path = OUTPUT_DIR / output_filename
        download_image(output, output_path)
        
        # Cleanup
        input_path.unlink()
        
        print(f"✅ Restored photo saved: {output_filename}")
        
        return FileResponse(
            output_path,
            media_type="image/png",
            filename=output_filename
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Restoration failed: {str(e)}")


@app.post("/remove-bg")
async def remove_background(file: UploadFile = File(...)):
    """
    Remove background from photo
    Free Model: Using rembg library (local processing)
    """
    try:
        # Import rembg (install if needed)
        try:
            from rembg import remove
        except ImportError:
            raise HTTPException(
                status_code=500,
                detail="rembg not installed. Run: pip install rembg"
            )
        
        # Save uploaded file
        input_path = save_upload_file(file)
        
        print(f"🔄 Removing background: {input_path.name}")
        
        # Open image
        input_image = Image.open(input_path)
        
        # Remove background
        output_image = remove(input_image)
        
        # Save result
        output_filename = f"nobg_{input_path.stem}.png"
        output_path = OUTPUT_DIR / output_filename
        output_image.save(output_path)
        
        # Cleanup
        input_path.unlink()
        
        print(f"✅ Background removed: {output_filename}")
        
        return FileResponse(
            output_path,
            media_type="image/png",
            filename=output_filename
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Background removal failed: {str(e)}")


@app.post("/upscale")
async def upscale_photo(file: UploadFile = File(...)):
    """
    Upscale photo resolution
    Free Model: Real-ESRGAN
    """
    try:
        # Save uploaded file
        input_path = save_upload_file(file)
        
        print(f"🔄 Upscaling photo: {input_path.name}")
        
        output = replicate.run(
            "nightmareai/real-esrgan:42fed1c4974146d4d2414e2be2c5277c7fcf05fcc3a73abf41610695738c1d7b",
            input={
                "image": open(input_path, "rb"),
                "scale": 4,
                "face_enhance": True
            }
        )
        
        # Download result
        output_filename = f"upscaled_{input_path.stem}.png"
        output_path = OUTPUT_DIR / output_filename
        download_image(output, output_path)
        
        # Cleanup
        input_path.unlink()
        
        print(f"✅ Upscaled photo saved: {output_filename}")
        
        return FileResponse(
            output_path,
            media_type="image/png",
            filename=output_filename
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upscaling failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting AI Photo Restore Backend...")
    print("📝 Make sure to set REPLICATE_API_TOKEN in .env file")
    uvicorn.run(app, host="0.0.0.0", port=8000)