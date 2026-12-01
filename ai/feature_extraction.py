
from ai.posture_features import extract_posture_features
from ai.hand_features import extract_hand_features
from ai.face_features import extract_face_features

import math


class FeatureExtractor:

    def __init__(self):

        # Store previous hand positions
        self.previous_hand_positions = {}

        # Store previous frame timestamp
        self.previous_timestamp_ms = None

    def extract(
        self,
        face_result,
        pose_result,
        hand_result,
        timestamp_ms
    ):

        # Extract individual feature groups
        face_features = extract_face_features(
            face_result
        )

        posture_features = extract_posture_features(
            pose_result
        )

        hand_features = extract_hand_features(
            hand_result
        )

        # Calculate time difference
        time_difference = None

        if self.previous_timestamp_ms is not None:

            time_difference = (
                timestamp_ms - self.previous_timestamp_ms
            ) / 1000.0

        current_hand_positions = {}

        # Calculate wrist movement speed
        if hand_result.hand_landmarks:

            for index, hand in enumerate(
                hand_result.hand_landmarks
            ):

                wrist_x = hand[0].x
                wrist_y = hand[0].y

                current_position = (wrist_x, wrist_y)

                speed = None

                if (
                    index in self.previous_hand_positions
                    and time_difference is not None
                    and time_difference > 0
                ):

                    previous_position = (
                        self.previous_hand_positions[index]
                    )

                    distance = math.sqrt(
                        (wrist_x - previous_position[0]) ** 2 +
                        (wrist_y - previous_position[1]) ** 2
                    )

                    speed = distance / time_difference

                hand_features[
                    f"hand_{index}_wrist_speed"
                ] = speed

                current_hand_positions[index] = current_position

        # Update previous positions
        self.previous_hand_positions = current_hand_positions

        self.previous_timestamp_ms = timestamp_ms

        # Combine all feature groups
        combined_features = {
            **face_features,
            **(posture_features or {}),
            **hand_features
        }

        return combined_features
