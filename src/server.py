"""Local attendance API and single-job camera worker."""

import csv
import os
import re
import subprocess
import sys
from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, request


def create_app(data_dir=None, camera_enabled=False, start_process=subprocess.Popen):
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=8192, TRUSTED_HOSTS=["localhost", "127.0.0.1", "[::1]"])
    data = Path(data_dir or Path(__file__).resolve().parents[1] / ".campus-data").resolve()
    lock = Lock()
    task = None
    worker = Path(__file__).with_name("camera_worker.py").resolve()

    def model_ready():
        marker = data / "active-model"
        if not marker.is_file():
            return False
        model_id = marker.read_text().strip()
        return bool(re.fullmatch(r"[a-f0-9]{32}", model_id)) and (
            data / "models" / model_id / "face_recognition_model.h5"
        ).is_file()

    def status():
        if task is None:
            return None
        name, process = task
        code = process.poll()
        state = "running" if code is None else "complete" if code == 0 else "failed"
        messages = {
            "running": "Job is running",
            "complete": "Job finished",
            "failed": "Job failed. See the local camera log.",
        }
        return {"name": name, "state": state, "message": messages[state]}

    def launch(name, args):
        nonlocal task
        if not camera_enabled:
            return jsonify(message="Camera support is disabled for this local service"), 403
        with lock:
            previous = status()
            if previous and previous["state"] == "running":
                return jsonify(message="Finish the active camera job first"), 409
            data.mkdir(parents=True, exist_ok=True)
            with (data / "camera.log").open("a", encoding="utf-8") as output:
                process = start_process(
                    [sys.executable, "-u", str(worker), str(data), *args],
                    cwd=data, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                )
            task = (name, process)
        return jsonify(message=f"{name} started on the local computer"), 202

    def payload():
        body = request.get_json(silent=True)
        return body if isinstance(body, dict) else {}

    @app.get("/api/health")
    def health():
        return jsonify(status="ok")

    @app.get("/api/status")
    def camera_status():
        with lock:
            return jsonify(cameraEnabled=camera_enabled, modelReady=model_ready(), task=status())

    @app.get("/api/logs")
    def logs():
        path = data / "recognition_log.csv"
        if not path.is_file():
            return jsonify(logs=[])
        with path.open(newline="", encoding="utf-8") as source:
            entries = [
                {key: row.get(key) or "" for key in (
                    "timestamp", "person_id", "person_name", "location", "confidence",
                )}
                for row in csv.DictReader(source)
                if all(row.get(key) for key in ("timestamp", "person_id", "person_name", "location"))
            ]
        return jsonify(logs=sorted(entries, key=lambda row: row["timestamp"], reverse=True))

    @app.post("/api/collect-faces")
    def collect_faces():
        body = payload()
        student_id = str(body.get("personId", ""))
        name = body.get("personName")
        if not re.fullmatch(r"[0-9]{1,12}", student_id) or not isinstance(name, str) or not 1 <= len(name.strip()) <= 100:
            return jsonify(message="Enter a numeric student ID and a name"), 400
        return launch("Enrollment", ["collect", str(int(student_id)), name.strip()])

    @app.post("/api/train-model")
    def train_model():
        if not request.is_json:
            return jsonify(message="Send an application/json request"), 415
        return launch("Training", ["train"])

    @app.post("/api/start-recognition")
    def recognize():
        body = payload()
        location = body.get("location")
        if not isinstance(location, str) or not 1 <= len(location.strip()) <= 80:
            return jsonify(message="Enter a check-in location"), 400
        if not model_ready():
            return jsonify(message="Train a model before starting recognition"), 409
        return launch("Recognition", ["recognize", location.strip()])

    return app


if __name__ == "__main__":
    create_app(os.environ.get("CAMPUS_DATA_DIR"), os.environ.get("CAMPUS_CAMERA") == "1").run(
        host="127.0.0.1", port=5000,
    )
