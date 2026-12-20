from io import BytesIO
import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image
from app.services.image_validation import read_validated_image

@pytest.mark.asyncio
async def test_valid_png_is_read_as_rgb():
    buffer = BytesIO()
    Image.new("L", (128, 128), 120).save(buffer, format="PNG")
    upload = UploadFile(filename="xray.png", file=BytesIO(buffer.getvalue()), headers={"content-type": "image/png"})
    _, image = await read_validated_image(upload, max_bytes=1024 * 1024, allowed_types=("image/png", "image/jpeg"))
    assert image.mode == "RGB"
    assert image.size == (128, 128)

@pytest.mark.asyncio
async def test_rejects_unsupported_content_type():
    upload = UploadFile(filename="xray.gif", file=BytesIO(b"GIF89a"), headers={"content-type": "image/gif"})
    with pytest.raises(HTTPException) as error:
        await read_validated_image(upload, max_bytes=1024, allowed_types=("image/png", "image/jpeg"))
    assert error.value.status_code == 415

@pytest.mark.asyncio
async def test_rejects_oversized_upload():
    upload = UploadFile(filename="xray.png", file=BytesIO(b"x" * 20), headers={"content-type": "image/png"})
    with pytest.raises(HTTPException) as error:
        await read_validated_image(upload, max_bytes=10, allowed_types=("image/png", "image/jpeg"))
    assert error.value.status_code == 413
