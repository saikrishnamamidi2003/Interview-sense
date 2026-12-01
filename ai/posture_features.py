
import math


def calculate_distance(point1, point2):

    return math.sqrt(
        (point1[0] - point2[0]) ** 2 +
        (point1[1] - point2[1]) ** 2
    )


def get_midpoint(point1, point2):

    return (
        (point1[0] + point2[0]) / 2,
        (point1[1] + point2[1]) / 2
    )


def extract_posture_features(pose_result):

    features = {}

    # Check whether pose is detected
    if not pose_result.pose_landmarks:

        return None

    landmarks = pose_result.pose_landmarks[0]

    # MediaPipe pose landmark indices
    nose = landmarks[0]

    left_shoulder = landmarks[11]
    right_shoulder = landmarks[12]

    left_hip = landmarks[23]
    right_hip = landmarks[24]

    required = [
        nose,
        left_shoulder,
        right_shoulder,
        left_hip,
        right_hip
    ]

    # Avoid calculating features from unreliable landmarks
    if any(
        getattr(point, "visibility", 1.0) < 0.5
        for point in required
    ):
        return None

    # Extract normalized coordinates
    nose_point = (nose.x, nose.y)

    left_shoulder_point = (
        left_shoulder.x,
        left_shoulder.y
    )

    right_shoulder_point = (
        right_shoulder.x,
        right_shoulder.y
    )

    left_hip_point = (
        left_hip.x,
        left_hip.y
    )

    right_hip_point = (
        right_hip.x,
        right_hip.y
    )

    # Calculate shoulder and hip centres
    shoulder_center = get_midpoint(
        left_shoulder_point,
        right_shoulder_point
    )

    hip_center = get_midpoint(
        left_hip_point,
        right_hip_point
    )

    # 1. Shoulder alignment difference
    shoulder_alignment = abs(
        left_shoulder.y - right_shoulder.y
    )

    # 2. Shoulder width
    shoulder_width = calculate_distance(
        left_shoulder_point,
        right_shoulder_point
    )

    # 3. Hip alignment difference
    hip_alignment = abs(
        left_hip.y - right_hip.y
    )

    # 4. Body inclination
    vertical_distance = abs(
        shoulder_center[1] - hip_center[1]
    )

    horizontal_difference = (
        shoulder_center[0] - hip_center[0]
    )

    body_inclination = math.degrees(
        math.atan2(
            horizontal_difference,
            max(vertical_distance, 0.0001)
        )
    )

    # 5. Head position relative to shoulders
    head_offset = (
        (nose_point[0] - shoulder_center[0]) /
        max(shoulder_width, 0.0001)
    )

    # 6. Shoulder-to-hip width ratio
    hip_width = calculate_distance(
        left_hip_point,
        right_hip_point
    )

    shoulder_hip_ratio = (
        shoulder_width / max(hip_width, 0.0001)
    )

    # Store numerical features
    features["shoulder_alignment"] = shoulder_alignment
    features["shoulder_width"] = shoulder_width
    features["hip_alignment"] = hip_alignment
    features["body_inclination"] = body_inclination
    features["head_offset"] = head_offset
    features["shoulder_hip_ratio"] = shoulder_hip_ratio

    # Store important landmark coordinates
    features["nose_x"] = nose.x
    features["nose_y"] = nose.y

    features["left_shoulder_x"] = left_shoulder.x
    features["left_shoulder_y"] = left_shoulder.y

    features["right_shoulder_x"] = right_shoulder.x
    features["right_shoulder_y"] = right_shoulder.y

    features["left_hip_x"] = left_hip.x
    features["left_hip_y"] = left_hip.y

    features["right_hip_x"] = right_hip.x
    features["right_hip_y"] = right_hip.y

    return features
