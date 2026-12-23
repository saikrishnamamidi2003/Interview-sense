
import time
import math
import cv2
import uuid

from dataset.dataset_writer import DatasetWriter


class DataCollector:

    LABELS = {
        0: "Upright",
        1: "Sideways Leaning",
        2: "Slouched"
    }

    def __init__(self, participant_id):

        self.writer = DatasetWriter()

        self.participant_id = participant_id
        self.session_id = uuid.uuid4().hex

        self.current_label = None
        self.recording = False

        self.sample_interval = 0.5
        self.last_saved_time = 0

        self.sample_counts = {
            0: 0,
            1: 0,
            2: 0
        }

        self.status = "Ready"

    def handle_key(self, key):

        if key == ord("1"):
            self.start_recording(0)

        elif key == ord("2"):
            self.start_recording(1)

        elif key == ord("3"):
            self.start_recording(2)

        elif key in (ord("s"), ord("S")):
            self.stop_recording()

    def start_recording(self, label):

        self.current_label = label
        self.recording = True
        self.last_saved_time = time.monotonic()
        self.status = "Recording"

        print(
            f"Recording: {self.LABELS[label]}"
        )

    def stop_recording(self):

        self.recording = False
        self.status = "Stopped"

        print("Recording stopped")

    def collect(self, features):

        if not self.recording:
            return

        current_time = time.monotonic()

        if (
            current_time - self.last_saved_time
            < self.sample_interval
        ):
            return

        self.last_saved_time = current_time

        for name in self.writer.FEATURE_NAMES:

            value = features.get(name)

        if(
            value is None
            or not math.isfinite(value)
            ):
                  print(f"Missing or invalid feature: {name}")
                  self.status = "Missing/invalid features"
                  return

        saved = self.writer.save_sample(
            features=features,
            label=self.current_label,
            participant_id=self.participant_id,
            session_id=self.session_id
        )

        if saved:

            self.sample_counts[
                self.current_label
            ] += 1

            self.status = "Recording"

            print(
                f"Saved: {self.LABELS[self.current_label]} "
                f"| Count: "
                f"{self.sample_counts[self.current_label]}"
            )

    def draw_status(self, frame):

        color = (
            (0, 255, 0)
            if self.recording
            else (0, 0, 255)
        )

        label_name = self.LABELS.get(
            self.current_label,
            "None"
        )

        lines = [
            f"Status: {self.status}",
            f"Label: {label_name}",
            f"Upright: {self.sample_counts[0]}",
            f"Leaning: {self.sample_counts[1]}",
            f"Slouched: {self.sample_counts[2]}",
            f"Total: {sum(self.sample_counts.values())}"
        ]

        for index, line in enumerate(lines):

            cv2.putText(
                frame,
                line,
                (10, 30 + index * 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        return frame
