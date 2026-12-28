import base64
from io import BytesIO
from urllib.parse import urlsplit

import pytest

from citewright.utils import config
from tests.first_pass_helpers import (
    isolated_first_pass,
    model_provider,
    response_with,
    run,
    sample_jpeg as jpeg,
)


@pytest.mark.parametrize(
    "enable_with,provider",
    [
        ("flag", "openai"),
        ("flag", "ollama"),
        ("saved config", "openai"),
        ("environment", "openai"),
        ("disabled", "openai"),
    ],
    ids=["flag-openai", "flag-ollama", "saved-config", "environment", "disabled"],
)
@pytest.mark.parametrize("suffix", [".jpg", ".BMP"])
def test_media_vision_activation_and_image_contents(
    tmp_path, jpeg, monkeypatch, model_provider, enable_with, provider, suffix
):
    monkeypatch.setenv("OPENAI_API_KEY", "vision-test-key")
    options = ["config", "--ai-provider", provider]
    if enable_with == "saved config":
        options.append("--ai-enabled")
    assert run(*options).exit_code == 0
    if enable_with == "environment":
        monkeypatch.setenv("CITEWRIGHT_AI_ENABLED", "true")
    config.reload_config()
    model_provider.create.return_value = response_with("Evening Shoreline")

    photo = jpeg(tmp_path / "IMG_0002.jpg")
    if suffix == ".BMP":
        from PIL import Image

        bitmap = photo.with_suffix(suffix)
        with Image.open(photo) as image:
            image.save(bitmap)
        photo.unlink()
        photo = bitmap
    photo_bytes = photo.read_bytes()
    args = ["media", str(tmp_path), "--execute"]
    if enable_with == "flag":
        args.append("--ai")
    result = run(*args)

    assert result.exit_code == 0
    if enable_with == "disabled":
        model_provider.create.assert_not_called()
        model_provider.openai.assert_not_called()
        expected = "20180704_test_camera_64x48.jpg" if suffix == ".jpg" else "64x48.bmp"
        assert (tmp_path / expected).read_bytes() == photo_bytes
        return

    model_provider.openai.assert_called_once()
    model_provider.create.assert_called_once()
    client_options = model_provider.openai.call_args.kwargs
    if provider == "ollama":
        assert client_options["base_url"] == "http://localhost:11434/v1"
        assert model_provider.create.call_args.kwargs["model"] == "llava"
    else:
        assert urlsplit(client_options["base_url"]).hostname == "api.openai.com"
        assert client_options["api_key"] == "vision-test-key"
    messages = model_provider.create.call_args.kwargs["messages"]
    image_urls = [
        item["image_url"]["url"]
        for message in messages if message["role"] == "user"
        for item in message["content"] if item["type"] == "image_url"
    ]
    assert len(image_urls) == 1
    media_type, encoded = image_urls[0].split(",", 1)
    decoded = base64.b64decode(encoded, validate=True)
    if suffix == ".BMP":
        assert media_type == "data:image/png;base64"
        assert decoded.startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(BytesIO(decoded)) as sent, Image.open(BytesIO(photo_bytes)) as original:
            assert sent.format == "PNG"
            assert sent.size == original.size
            assert sent.convert("RGB").tobytes() == original.convert("RGB").tobytes()
        expected = "evening_shoreline.bmp"
    else:
        assert media_type == "data:image/jpeg;base64"
        assert decoded == photo_bytes
        expected = "20180704_evening_shoreline.jpg"
    assert (tmp_path / expected).read_bytes() == photo_bytes


@pytest.mark.parametrize("flags,expected_calls", [((), 0), (("--ai",), 1)])
def test_media_environment_override_and_explicit_flag(
    tmp_path, jpeg, monkeypatch, model_provider, flags, expected_calls
):
    monkeypatch.setenv("OPENAI_API_KEY", "vision-test-key")
    assert run("config", "--ai-provider", "openai", "--ai-enabled").exit_code == 0
    monkeypatch.setenv("CITEWRIGHT_AI_ENABLED", "false")
    config.reload_config()
    model_provider.create.return_value = response_with("Evening Shoreline")
    photo = jpeg(tmp_path / "IMG_0002.jpg")

    result = run("media", str(photo), *flags)

    assert result.exit_code == 0
    assert model_provider.create.call_count == expected_calls
    assert f"Vision model: {'Enabled' if expected_calls else 'Disabled'}" in result.output
