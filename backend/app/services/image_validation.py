"""Defensive validation for uploaded image files."""
from io import BytesIO
from PIL import Image, UnidentifiedImageError
from fastapi import HTTPException, UploadFile

async def read_validated_image(upload: UploadFile, *, max_bytes: int, allowed_types: tuple[str, ...]) -> tuple[bytes, Image.Image]:
    content_type = (upload.content_type or "").lower().split(";")[0].strip()
    if content_type not in allowed_types:
        raise HTTPException(status_code=415, detail="Only JPEG and PNG images are accepted.")
    data = await upload.read(max_bytes + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"Image exceeds the {max_bytes // (1024 * 1024)} MB upload limit.")
    try:
        with Image.open(BytesIO(data)) as probe:
            probe.verify()
        with Image.open(BytesIO(data)) as source:
            image = source.convert("RGB")
            if image.width < 64 or image.height < 64:
                raise HTTPException(status_code=422, detail="Image dimensions must be at least 64 × 64 pixels.")
            if image.width * image.height > 40_000_000:
                raise HTTPException(status_code=422, detail="Image dimensions are too large to process safely.")
            return data, image.copy()
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=422, detail="The uploaded file is not a valid readable image.")
