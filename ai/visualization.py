
import cv2
import mediapipe as mp

from mediapipe.tasks.python.vision import (
    FaceLandmarksConnections,
    PoseLandmarksConnections,
    HandLandmarksConnections
)


def draw_landmarks(frame, face_result, pose_result, hand_result):

    # Draw face landmarks
    if face_result.face_landmarks:

        for face in face_result.face_landmarks:

            for landmark in face:

                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])

                cv2.circle(
                    frame,
                    (x, y),
                    1,
                    (0, 255, 0),
                    -1
                )

    # Draw pose landmarks and connections
    if pose_result.pose_landmarks:

        for pose in pose_result.pose_landmarks:

            points = []

            for landmark in pose:

                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])

                points.append((x, y))

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (255, 0, 0),
                    -1
                )

            for connection in PoseLandmarksConnections.POSE_LANDMARKS:

                start = points[connection.start]
                end = points[connection.end]

                cv2.line(
                    frame,
                    start,
                    end,
                    (255, 255, 0),
                    2
                )

    # Draw hand landmarks and connections
    if hand_result.hand_landmarks:

        for hand in hand_result.hand_landmarks:

            points = []

            for landmark in hand:

                x = int(landmark.x * frame.shape[1])
                y = int(landmark.y * frame.shape[0])

                points.append((x, y))

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 0, 255),
                    -1
                )

            for connection in HandLandmarksConnections.HAND_CONNECTIONS:

                start = points[connection.start]
                end = points[connection.end]

                cv2.line(
                    frame,
                    start,
                    end,
                    (0, 255, 255),
                    2
                )

    return frame
