"""Run the image detector web UI (PyTorch locally or lightweight ONNX Runtime in cloud)."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from urllib.request import urlopen
import uuid

from PIL import Image, UnidentifiedImageError

MAX_BYTES = 10 * 1024 * 1024


class DetectorServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR lets two copies serve competing pages on one port.
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def ensure_file(target_path: str, download_url: str = "") -> Path:
    """Return an existing model path, optionally downloading from a URL."""
    target = Path(target_path).expanduser()
    if target.is_file():
        return target
    if not download_url:
        raise FileNotFoundError(
            f"Model file not found at {target}. Provide the file or set CHECKPOINT_URL / ONNX_MODEL_URL."
        )
    if urlparse(download_url).scheme not in {"https", "http"}:
        raise ValueError("Download URL must use http:// or https://")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    print(f"Downloading model from {download_url} -> {target} ...", flush=True)
    try:
        with urlopen(download_url, timeout=180) as response, tmp_path.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp_path, target)
    finally:
        tmp_path.unlink(missing_ok=True)
    return target


def load_predictor(args):
    """Load either lightweight ONNX Runtime or full PyTorch predictor."""
    use_onnx = bool(args.onnx) or (
        not Path(args.checkpoint).expanduser().is_file()
        and not args.checkpoint_url
        and Path("checkpoints/ddcar_net_int8.onnx").is_file()
    )
    if use_onnx:
        from onnx_inference import OnnxDetector

        onnx_path = args.onnx or "checkpoints/ddcar_net_int8.onnx"
        resolved = ensure_file(onnx_path, args.onnx_url)
        detector = OnnxDetector(resolved)
        return detector.model_name, "onnx", detector.predict_image

    from inference import predict_image
    from pipeline import load_trained_model, resolve_device

    ckpt_path = ensure_file(args.checkpoint, args.checkpoint_url)
    device = resolve_device("auto")
    model, config, checkpoint = load_trained_model(ckpt_path, device)
    threshold = checkpoint.get("decision_threshold", 0.5)
    model_name = checkpoint.get("model_name", "DDCAR_Net")

    def run_torch(path):
        result, _, _ = predict_image(model, config, path, device, threshold)
        return result

    return model_name, "pytorch", run_torch


def main():
    default_host = os.environ.get("HOST") or ("0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    default_port = int(os.environ.get("PORT", "8000"))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=os.environ.get("CHECKPOINT_PATH", "checkpoints/ddcar_net_best.pt"))
    parser.add_argument("--checkpoint-url", default=os.environ.get("CHECKPOINT_URL", ""))
    parser.add_argument("--onnx", default=os.environ.get("ONNX_MODEL_PATH", ""))
    parser.add_argument("--onnx-url", default=os.environ.get("ONNX_MODEL_URL", ""))
    parser.add_argument("--host", default=default_host)
    parser.add_argument("--port", type=int, default=default_port)
    args = parser.parse_args()

    model_name, backend, run_predict = load_predictor(args)
    page_path = Path(__file__).with_name("web") / "index.html"

    class Handler(BaseHTTPRequestHandler):
        def send_content(self, status, content_type, body):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status, payload):
            self.send_content(status, "application/json", json.dumps(payload).encode())

        def do_GET(self):
            if self.path == "/":
                self.send_content(200, "text/html; charset=utf-8", page_path.read_bytes())
            elif self.path == "/health":
                self.send_json(200, {"status": "ok", "model": model_name, "backend": backend})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/predict":
                self.send_error(404)
                return
            length = self.headers.get("Content-Length", "")
            if not length.isascii() or not length.isdecimal() or len(length) > 10:
                self.send_json(400, {"error": "Invalid upload."})
                return
            size = int(length)
            if not 0 < size <= MAX_BYTES:
                self.send_json(413, {"error": "Choose an image up to 10 MB."})
                return
            try:
                with TemporaryDirectory() as work:
                    path = Path(work) / "upload"
                    self.connection.settimeout(20)
                    data = self.rfile.read(size)
                    if len(data) != size:
                        self.send_json(400, {"error": "Upload was incomplete."})
                        return
                    path.write_bytes(data)
                    with Image.open(path) as source:
                        if source.format not in {"JPEG", "PNG", "WEBP"}:
                            raise ValueError("Unsupported image format")
                        if source.width * source.height > 20_000_000:
                            raise ValueError("Image exceeds the pixel limit")
                        source.load()
                    result = run_predict(path)
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
                self.send_json(400, {"error": "Choose a valid JPEG, PNG, or WebP image under 20 megapixels."})
                return
            self.send_json(200, {key: result[key] for key in ("prediction", "probability_fake", "threshold")})

    with DetectorServer((args.host, args.port), Handler) as server:
        print(f"DDCAR-Net ({backend}) is ready at http://{args.host}:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
