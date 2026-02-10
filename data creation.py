import cv2
import csv
import mediapipe as mp

GESTURE_LABEL = "backward"   # 🔴 CHANGE THIS EACH TIME
CSV_FILE = "new_data.csv"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)

with open(CSV_FILE, "a", newline="") as f:
    writer = csv.writer(f)

    print("Press S to save frame | Q to quit")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            wrist = hand.landmark[0]

            features = []
            for lm in hand.landmark:

                features.extend([
                    lm.x - wrist.x,
                    lm.y - wrist.y,
                    lm.z - wrist.z
                ])

            if len(features) == 63:
                cv2.putText(frame, "Press S to save",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            1, (0,255,0), 2)

                key = cv2.waitKey(1)
                if key == ord('s'):
                    writer.writerow([GESTURE_LABEL] + features)
                    print("Saved", GESTURE_LABEL)

        cv2.imshow("Data Collection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
