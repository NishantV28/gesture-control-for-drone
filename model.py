import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import tensorflow as tf

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

CSV_PATH = "new_data.csv"
MODEL_PATH = "gesture_ann_model.h5"
LABEL_PATH = "gesture_labels.npy"

NUM_LANDMARKS = 21
FEATURES_PER_LANDMARK = 3
TOTAL_FEATURES = NUM_LANDMARKS * FEATURES_PER_LANDMARK

EPOCHS = 40
CONF_THRESHOLD = 0.80

print("[INFO] Loading CSV...")
df = pd.read_csv(CSV_PATH)

y = df.iloc[:, 0].values      
X = df.iloc[:, 1:].values     


label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

np.save(LABEL_PATH, label_encoder.classes_)
print("[INFO] Classes:", label_encoder.classes_)


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)


class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_encoded),
    y=y_encoded
)
class_weights = dict(enumerate(class_weights))

if not os.path.exists(MODEL_PATH):

    print("[INFO] Training ANN model...")

    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu',
                              input_shape=(TOTAL_FEATURES,)),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(len(label_encoder.classes_),
                              activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(
        X_train, y_train,
        epochs=EPOCHS,
        validation_data=(X_test, y_test),
        class_weight=class_weights
    )

    model.save(MODEL_PATH)
    print("[INFO] ANN Model trained & saved")

else:
    print("[INFO] Loading trained model...")

model = tf.keras.models.load_model(MODEL_PATH)
labels = np.load(LABEL_PATH, allow_pickle=True)


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


def extract_features(hand_landmarks):
    features = []
    wrist = hand_landmarks.landmark[0]

    for lm in hand_landmarks.landmark:
        features.extend([
            lm.x - wrist.x,
            lm.y - wrist.y,
            lm.z - wrist.z
        ])

    return features

cap = cv2.VideoCapture(0)
print("[INFO] Camera started (press q to quit)")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame, hand, mp_hands.HAND_CONNECTIONS
            )

            feature_vec = extract_features(hand)

            if len(feature_vec) == TOTAL_FEATURES:
                feature_vec = np.array(feature_vec).reshape(1, -1)
                feature_vec = scaler.transform(feature_vec)

                preds = model.predict(feature_vec, verbose=0)
                conf = np.max(preds)
                gesture = labels[np.argmax(preds)]

                if conf > CONF_THRESHOLD:
                    text = f"{gesture} ({conf:.2f})"
                else:
                    text = "Detecting..."

                cv2.putText(
                    frame, text,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2
                )

    cv2.imshow("Gesture Control (ANN)", frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
