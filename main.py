import cv2
from hand_detector import HandDetector

# Open webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Set camera size
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Create hand detector object
detector = HandDetector()

while True:

    # Read frame from webcam
    success, frame = cap.read()

    if not success:
        print("Failed to read frame")
        break

    # Flip frame horizontally
    frame = cv2.flip(frame, 1)

    # Detect hands
    frame = detector.detect_hands(frame)

    # Get hand landmarks
    landmarks = detector.get_landmarks(frame)

    # If hand detected
    if len(landmarks) != 0:

        # Detect fingers
        fingers = detector.fingers_up(landmarks)

        # Count fingers
        total_fingers = fingers.count(1)

        # Gesture recognition
        gesture = ""

        if total_fingers == 0:
            gesture = "STOP"

        elif total_fingers == 1:
            gesture = "ONE"

        elif total_fingers == 2:
            gesture = "PEACE"

        elif total_fingers == 3:
            gesture = "THREE"

        elif total_fingers == 4:
            gesture = "FOUR"

        elif total_fingers == 5:
            gesture = "HELLO"

        # Display gesture text
        cv2.putText(
            frame,
            f'Gesture: {gesture}',
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    # Show webcam window
    cv2.imshow("Sign Language Translator", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release webcam
cap.release()
cv2.destroyAllWindows()