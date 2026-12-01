
import cv2
import time

from ai.face_detection import FaceDetector
from ai.pose_detection import PoseDetector
from ai.hand_detection import HandDetector
from ai.feature_extraction import FeatureExtractor

from ai.visualization import draw_landmarks


def start_interview_analysis():

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Webcam unavailable")
        return

    face_detector = None
    pose_detector = None
    hand_detector = None

    try:

        # Initialize AI detectors
        face_detector = FaceDetector(
            "ai/models/face_landmarker.task"
        )

        pose_detector = PoseDetector(
            "ai/models/pose_landmarker.task"
        )

        hand_detector = HandDetector(
            "ai/models/hand_landmarker.task"
        )

        # Initialize feature extractor
        feature_extractor = FeatureExtractor()
        frame_count = 0

        start_time = time.monotonic()
        previous_timestamp = -1

        print("InterviewSense AI started!")
        print("Press Q to exit")

        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to capture webcam frame")
                break

            # OpenCV uses BGR, MediaPipe expects RGB
            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            timestamp_ms = max(
                timestamp_ms,
                previous_timestamp + 1
            )

            previous_timestamp = timestamp_ms

            # AI face detection
            face_result = face_detector.detect(
                rgb_frame,
                timestamp_ms
            )

            # AI pose detection
            pose_result = pose_detector.detect(
                rgb_frame,
                timestamp_ms
            )

            # AI hand detection
            hand_result = hand_detector.detect(
                rgb_frame,
                timestamp_ms
            )

            # Extract numerical features
            features = feature_extractor.extract(
                face_result,
                pose_result,
                hand_result,
                timestamp_ms
            )

            frame_count += 1

            # Print features every 30 frames
            if frame_count % 30 == 0:

                print("\n========== INTERVIEW FEATURES ==========")

                for feature_name, feature_value in features.items():
                    print(f"{feature_name}: {feature_value}")

                print("========================================")

            # Draw detected landmarks
            frame = draw_landmarks(
                frame,
                face_result,
                pose_result,
                hand_result
            )

            # Display detection status
            face_status = (
                "Detected" if face_result.face_landmarks
                else "Not detected"
            )

            pose_status = (
                "Detected" if pose_result.pose_landmarks
                else "Not detected"
            )

            hand_status = (
                "Detected" if hand_result.hand_landmarks
                else "Not detected"
            )

            cv2.putText(
                frame,
                f"Face: {face_status}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Pose: {pose_status}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )

            cv2.putText(
                frame,
                f"Hands: {hand_status}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "InterviewSense - AI Analysis",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except Exception as error:

        print("Analysis error:", error)

    finally:

        camera.release()

        if face_detector:
            face_detector.close()

        if pose_detector:
            pose_detector.close()

        if hand_detector:
            hand_detector.close()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    start_interview_analysis()
