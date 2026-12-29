"""Transcribe a short WAV through the local desktop server. Python 3.9+."""

import argparse
import http.client
import json
from pathlib import Path
import secrets


def request(method, path, body=None, headers=None):
    # A direct loopback connection avoids proxies and automatic redirects.
    client = http.client.HTTPConnection("127.0.0.1", 7342, timeout=120)
    try:
        client.request(method, path, body=body, headers=headers or {})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} on {path}. Check docs/API.md.")
        return json.load(response)
    finally:
        client.close()


def transcribe(path, model="whisper:tiny"):
    models = request("GET", "/v1/models")
    if not any(
        item.get("id") == model
        and item.get("local") is True
        and item.get("capability") == "transcribe"
        for item in models.get("data", [])
    ):
        raise RuntimeError("Local transcription model unavailable. Check melstride ls.")

    # Buffer a short clip for clarity. Stream large uploads in production.
    boundary = secrets.token_hex(16)
    fields = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\njson\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="speech.wav"\r\n'
        'Content-Type: audio/wav\r\n\r\n'
    )
    result = request(
        "POST", "/v1/audio/transcriptions",
        fields.encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode(),
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    return result["text"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--model", default="whisper:tiny")
    args = parser.parse_args()
    try:
        print(transcribe(args.wav, args.model))
    except ConnectionRefusedError:
        parser.exit(1, "Start melstride serve on 127.0.0.1:7342 first.\n")
    except (OSError, RuntimeError, http.client.HTTPException, ValueError) as error:
        parser.exit(1, f"{error}\n")
