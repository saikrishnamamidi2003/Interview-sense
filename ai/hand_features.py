
import math


def calculate_distance(point1, point2):

    return math.sqrt(
        (point1[0] - point2[0]) ** 2 +
        (point1[1] - point2[1]) ** 2
    )


def extract_hand_features(hand_result):

    features = {}

    if not hand_result.hand_landmarks:
        return features

    features["hand_count"] = len(
        hand_result.hand_landmarks
    )

    for hand_index, hand in enumerate(
        hand_result.hand_landmarks
    ):

        prefix = f"hand_{hand_index}"

        # Extract all 21 landmark coordinates
        points = []

        for landmark_index, landmark in enumerate(hand):

            x = landmark.x
            y = landmark.y

            points.append((x, y))

            features[
                f"{prefix}_landmark_{landmark_index}_x"
            ] = x

            features[
                f"{prefix}_landmark_{landmark_index}_y"
            ] = y

        # Important hand landmarks
        wrist = points[0]

        thumb_tip = points[4]
        index_tip = points[8]
        middle_tip = points[12]
        ring_tip = points[16]
        little_tip = points[20]

        # Calculate palm width
        palm_width = calculate_distance(
            points[5],
            points[17]
        )

        palm_width = max(palm_width, 0.0001)

        # Distance between thumb and index finger
        thumb_index_distance = (
            calculate_distance(
                thumb_tip,
                index_tip
            ) / palm_width
        )

        # Distance between index and little finger
        finger_spread = (
            calculate_distance(
                index_tip,
                little_tip
            ) / palm_width
        )

        # Average distance of fingertips from wrist
        fingertip_distances = [
            calculate_distance(wrist, thumb_tip),
            calculate_distance(wrist, index_tip),
            calculate_distance(wrist, middle_tip),
            calculate_distance(wrist, ring_tip),
            calculate_distance(wrist, little_tip)
        ]

        average_finger_distance = (
            sum(fingertip_distances) /
            len(fingertip_distances)
        )

        average_finger_distance /= palm_width

        # Store hand features
        features[f"{prefix}_wrist_x"] = wrist[0]
        features[f"{prefix}_wrist_y"] = wrist[1]

        features[f"{prefix}_palm_width"] = palm_width

        features[
            f"{prefix}_thumb_index_distance"
        ] = thumb_index_distance

        features[
            f"{prefix}_finger_spread"
        ] = finger_spread

        features[
            f"{prefix}_average_finger_distance"
        ] = average_finger_distance

    return features
