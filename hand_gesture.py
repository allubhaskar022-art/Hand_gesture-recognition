import cv2
import mediapipe as mp

# Initialize webcam and MediaPipe
cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Detect up to 6 hands
hands = mp_hands.Hands(max_num_hands=6, min_detection_confidence=0.7)

# Landmark tip IDs
tip_ids = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky

def get_finger_count(hand_landmarks):
    lm = hand_landmarks.landmark
    fingers = []

    # Thumb (horizontal check)
    if lm[tip_ids[0]].x < lm[tip_ids[0] - 1].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other fingers (vertical check)
    for i in range(1, 5):
        if lm[tip_ids[i]].y < lm[tip_ids[i] - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return sum(fingers)

# Fullscreen setup
cv2.namedWindow("Finger Number Detection", cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty("Finger Number Detection",
                      cv2.WND_PROP_FULLSCREEN,
                      cv2.WINDOW_FULLSCREEN)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    frame = cv2.flip(frame, 1)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    total_fingers = 0

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)
            total_fingers += get_finger_count(handLms)

    # Display total fingers
    cv2.putText(frame, f'Total Fingers: {total_fingers}', (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)

    cv2.imshow("Finger Number Detection", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()