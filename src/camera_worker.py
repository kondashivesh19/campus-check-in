"""Run hardware and model jobs in a separate, local process."""

import os
import sys
import tempfile
from pathlib import Path
from uuid import uuid4


def train(data):
    os.environ.setdefault("MPLBACKEND", "Agg")
    from training import create_npz_dataset, train_model

    models = data / "models"
    models.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=models) as directory:
        build = Path(directory)
        os.chdir(build)
        if not create_npz_dataset(data_dir=data / "face_data", names_path=data / "person_names.json"):
            raise RuntimeError("Collect enrollment samples before training")
        model, _ = train_model()
        if model is None:
            raise RuntimeError("Training did not produce a model")
        os.chdir(data)
        model_id = uuid4().hex
        build.rename(models / model_id)

    marker = data / "active-model.tmp"
    marker.write_text(model_id, encoding="utf-8")
    marker.replace(data / "active-model")


def main(data, command, args):
    if command == "collect":
        from face_data_collection import FaceDataCollector

        student_id, name = args
        collector = FaceDataCollector(data_dir=data / "face_data", names_path=data / "person_names.json")
        if not collector.collect_face_data(student_id, name):
            raise RuntimeError("No samples were captured")
    elif command == "train":
        train(data)
    elif command == "recognize":
        from recognizing import start_recognition

        model_id = (data / "active-model").read_text().strip()
        model_dir = data / "models" / model_id
        if not start_recognition(
            model_path=model_dir / "face_recognition_model.h5",
            names_path=model_dir / "label_names.json",
            csv_path=data / "recognition_log.csv",
            location=args[0],
        ):
            raise RuntimeError("Recognition could not start or lost the camera")
    else:
        raise ValueError("Unknown job")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
