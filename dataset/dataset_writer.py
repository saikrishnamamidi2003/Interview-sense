import csv
import os
from datetime import datetime


class DatasetWriter:

    FEATURE_NAMES = [
        "shoulder_alignment",
        "shoulder_width",
        "hip_alignment",
        "body_inclination",
        "head_offset",
        "shoulder_hip_ratio"
    ]

    def __init__(
        self,
        file_path="dataset/posture_dataset.csv"
    ):

        self.file_path = file_path

        self.columns = [
            "timestamp",
            "participant_id",
            "session_id"
        ] + self.FEATURE_NAMES + ["label"]

        os.makedirs(
            os.path.dirname(self.file_path),
            exist_ok=True
        )

        self.initialize_dataset()

    def initialize_dataset(self):

        if (
            not os.path.exists(self.file_path)
            or os.path.getsize(self.file_path) == 0
        ):

            with open(
                self.file_path,
                mode="w",
                newline="",
                encoding="utf-8"
            ) as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=self.columns
                )

                writer.writeheader()

    def save_sample(
        self,
        features,
        label,
        participant_id,
        session_id
    ):

        if label not in [0, 1, 2]:
            return False

        for name in self.FEATURE_NAMES:

            if features.get(name) is None:
                return False

        row = {
            "timestamp": datetime.now().isoformat(),
            "participant_id": participant_id,
            "session_id": session_id
        }

        for name in self.FEATURE_NAMES:

            row[name] = features[name]

        row["label"] = label

        with open(
            self.file_path,
            mode="a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=self.columns
            )

            writer.writerow(row)

        return True