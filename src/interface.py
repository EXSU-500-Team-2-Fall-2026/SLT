"""Local dermoscopy upload demo. Run with python -m src.interface."""
import base64
import hashlib
import io
import os
import json
import csv
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 16_000_000
SCORE_LOCK = threading.Lock()


def cnn_overlay(path, loaded):
    """Use the study's existing Grad-CAM method and a bounded-size preview."""
    from src.explain.gradcam import grad_cam, overlay_heatmap
    from src.models.cnn import get_transforms

    with Image.open(path) as opened:
        image = opened.convert("RGB")
    tensor = get_transforms(loaded["cnn_image_size"], train=False)(image)
    cam, _ = grad_cam(loaded["models"]["cnn"], tensor)
    image.thumbnail((768, 768))
    overlay = overlay_heatmap(image, cam)
    with io.BytesIO() as buffer:
        overlay.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def load_study_model():
    reports = ROOT / "reports/v2"
    frozen = json.loads((reports / "final/run_record.json").read_text())["frozen"]
    for name, record in frozen.items():
        checkpoint = ROOT / record["model_file"]
        if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != record["model_sha256"]:
            return None, f"Missing or incorrect study checkpoint for {name}."
    from src.predict import load_models

    loaded = load_models(ROOT / "models", reports)
    if loaded["skipped"]:
        return None, "Unable to load all study models. Check the Python dependencies."
    for name, record in frozen.items():
        loaded["calibrators"][name] = record["calibrator"]
        loaded["thresholds"][name] = record["threshold"]
    return loaded, None


with (ROOT / "reports/dataset/body_site.csv").open() as site_table:
    BODY_SITES = {row["site"] for row in csv.DictReader(site_table)}


class ReviewHandler(BaseHTTPRequestHandler):
    def respond(self, status, body, content_type="application/json"):
        if content_type == "application/json":
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.respond(200, (ROOT / "interface/index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path in {"/app.js", "/style.css", "/assets/ISIC_0034524.jpg"}:
            path = ROOT / "interface" / self.path[1:]
            mime = {".js": "application/javascript", ".css": "text/css", ".jpg": "image/jpeg"}
            self.respond(200, path.read_bytes(), mime[path.suffix])
        elif self.path == "/status":
            self.respond(200, {"available": self.server.model is not None, "message": self.server.problem})
        else:
            self.respond(404, {"error": "Page unavailable."})

    def do_POST(self):
        if self.path != "/predict":
            return self.respond(404, {"error": "Unknown endpoint."})
        if self.headers.get_content_type() not in ("image/jpeg", "image/png"):
            return self.respond(415, {"error": "Choose a JPEG or PNG image."})
        if self.server.model is None:
            return self.respond(503, {"error": self.server.problem})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            return self.respond(413, {"error": "Choose a nonempty image up to 10 MiB."})
        try:
            age = self.headers.get("X-Case-Age") or None
            age = int(age) if age is not None else None
            if age is not None and not 0 <= age <= 120:
                raise ValueError
            sex = self.headers.get("X-Case-Sex") or None
            site = self.headers.get("X-Case-Site") or None
            if sex not in (None, "female", "male") or (site and site not in BODY_SITES):
                raise ValueError
        except ValueError:
            return self.respond(422, {"error": "Check the age, sex, and body site."})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image"
            data = self.rfile.read(length)
            if len(data) != length:
                return self.respond(400, {"error": "Incomplete upload."})
            path.write_bytes(data)
            try:
                with Image.open(path, formats=["JPEG", "PNG"]) as image:
                    if image.width * image.height > MAX_PIXELS or getattr(image, "n_frames", 1) != 1:
                        return self.respond(422, {"error": "Use a single image up to 16 megapixels."})
                    image.load()
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                return self.respond(422, {"error": "Unable to read this image."})
            try:
                from src.predict import predict_image
                loaded = self.server.model
                if age is None and sex is None and site is None:
                    loaded = {**loaded, "models": {k: v for k, v in loaded["models"].items() if k != "metadata_baseline"}}
                # Serialize inference and Grad-CAM on shared model instances.
                if not SCORE_LOCK.acquire(blocking=False):
                    return self.respond(503, {"error": "The scoring service is busy. Please try again."})
                try:
                    result = predict_image(path, loaded, age=age, sex=sex or "unknown", localization=site or "unknown")
                    if "cnn" in result:
                        try:
                            result["cnn"]["gradcam_png"] = cnn_overlay(path, loaded)
                        except Exception:
                            result["cnn"]["gradcam_error"] = "Grad-CAM is unavailable for this image."
                finally:
                    SCORE_LOCK.release()
                self.respond(200, result)
            except Exception:
                self.respond(500, {"error": "Unable to score this image."})


if __name__ == "__main__":
    # Local by default; a hosting provider supplies PORT for public deployment.
    port = int(os.environ.get("PORT", "8000"))
    host = "0.0.0.0" if "PORT" in os.environ else "127.0.0.1"
    with ThreadingHTTPServer((host, port), ReviewHandler) as server:
        server.model, server.problem = load_study_model()
        print(server.problem or "Three study models loaded.", flush=True)
        print(f"Listening on {host}:{port}", flush=True)
        server.serve_forever()
