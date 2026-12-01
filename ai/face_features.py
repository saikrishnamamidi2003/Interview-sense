
def extract_face_features(face_result):

    features = {}

    # Check whether face is detected
    if not face_result.face_landmarks:

        features["face_visible"] = 0
        return features

    face = face_result.face_landmarks[0]

    features["face_visible"] = 1

    # Extract landmark coordinates
    x_coordinates = [
        landmark.x for landmark in face
    ]

    y_coordinates = [
        landmark.y for landmark in face
    ]

    # Calculate bounding box
    min_x = min(x_coordinates)
    max_x = max(x_coordinates)

    min_y = min(y_coordinates)
    max_y = max(y_coordinates)

    # Calculate face centre
    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2

    # Calculate face dimensions
    face_width = max_x - min_x
    face_height = max_y - min_y

    features["face_center_x"] = center_x
    features["face_center_y"] = center_y

    features["face_width"] = face_width
    features["face_height"] = face_height

    features["face_aspect_ratio"] = (
        face_width / max(face_height, 0.0001)
    )

    # Extract facial blendshape scores
    if face_result.face_blendshapes:

        blendshapes = face_result.face_blendshapes[0]

        for category in blendshapes:

            category_name = category.category_name
            score = category.score

            features[
                f"blendshape_{category_name}"
            ] = score

    return features
