
import cv2


def start_webcam():

    # Open the default webcam
    camera = cv2.VideoCapture(0)

    # Check whether webcam is accessible
    if not camera.isOpened():
        print("Error: Could not access webcam")
        return

    print("Webcam started successfully!")
    print("Press Q to close the webcam")

    while True:

        # Capture a frame
        success, frame = camera.read()

        if not success:
            print("Error: Unable to capture frame")
            break

        # Display the captured frame
        cv2.imshow("InterviewSense - Live Webcam", frame)

        # Exit when Q is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release webcam resources
    camera.release()

    # Close all OpenCV windows
    cv2.destroyAllWindows()


if __name__ == "__main__":
    start_webcam()
