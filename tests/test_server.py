import csv
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from server import create_app


class AttendanceApiTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_logs_are_empty_before_first_check_in_and_sorted_after(self):
        client = create_app(self.root).test_client()
        self.assertEqual(client.get("/api/logs").get_json(), {"logs": []})
        with (self.root / "recognition_log.csv").open("w", newline="") as destination:
            writer = csv.writer(destination)
            writer.writerow(["timestamp", "person_id", "person_name", "location", "confidence"])
            writer.writerow(["2026-01-02 08:00:00", "1", "Demo, Student", "Library", "0.95"])
            writer.writerow(["2026-01-02 09:00:00", "2", "Demo Student", "Lab", "0.90"])
        records = client.get("/api/logs").get_json()["logs"]
        self.assertEqual([record["person_id"] for record in records], ["2", "1"])
        self.assertEqual(records[1]["person_name"], "Demo, Student")

    def test_camera_is_opt_in(self):
        client = create_app(self.root).test_client()
        payload = {"personId": "100", "personName": "Demo Student"}
        self.assertEqual(client.post("/api/collect-faces", json=payload).status_code, 403)
        self.assertFalse(client.get("/api/status").get_json()["cameraEnabled"])

    def test_camera_jobs_are_serialized_and_status_is_observable(self):
        started = []

        class Job:
            result = None

            def poll(self):
                return self.result

        job = Job()

        def start(args, **kwargs):
            started.append((args, kwargs["cwd"]))
            return job

        client = create_app(self.root, camera_enabled=True, start_process=start).test_client()
        self.assertEqual(client.post("/api/collect-faces", json={"personId": "alpha"}).status_code, 400)
        payload = {"personId": "100", "personName": "Demo Student"}
        self.assertEqual(client.post("/api/collect-faces", json=payload).status_code, 202)
        self.assertEqual(client.post("/api/train-model", json={}).status_code, 409)
        self.assertEqual(len(started), 1)
        self.assertEqual(client.get("/api/status").get_json()["task"]["state"], "running")
        job.result = 0
        self.assertEqual(client.get("/api/status").get_json()["task"]["state"], "complete")


if __name__ == "__main__":
    unittest.main()
