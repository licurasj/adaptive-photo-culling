import io

import pytest
from PIL import Image


def make_jpeg(path, size=(64, 48), color=(200, 120, 40), exif=True):
    """Write a tiny generated JPEG, optionally with an EXIF block."""
    image = Image.new("RGB", size, color)
    kwargs = {}
    if exif:
        data = Image.Exif()
        data[0x010F] = "TestMake"  # Make
        data[0x0110] = "TestModel"  # Model
        kwargs["exif"] = data.tobytes()
    image.save(path, "JPEG", quality=90, **kwargs)
    return path


def jpeg_bytes(size=(320, 240), color=(10, 160, 90)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "JPEG")
    return buffer.getvalue()


@pytest.fixture
def jpeg_file(tmp_path):
    return make_jpeg(tmp_path / "IMG_0001.JPG")


@pytest.fixture(autouse=True)
def app_data(tmp_path_factory, monkeypatch):
    """Every test gets its own app data folder, never the user's real one."""
    folder = tmp_path_factory.mktemp("appdata")
    monkeypatch.setenv("PHOTOCULL_DATA", str(folder))
    return folder
