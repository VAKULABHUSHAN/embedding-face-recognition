import cv2
import face_recognition
import pickle
import os
import numpy as np
import time

EMBEDDINGS_FILE = "faces.pkl"

# =========================
# LOAD DATA
# =========================
if os.path.exists(EMBEDDINGS_FILE):
    with open(EMBEDDINGS_FILE, "rb") as f:
        embedding_store = pickle.load(f)
else:
    embedding_store = {}

print("Loaded:", list(embedding_store.keys()))

# Flatten data
known_encodings = []
known_names = []

for name, enc_list in embedding_store.items():
    for enc in enc_list:
        known_encodings.append(enc)
        known_names.append(name)

# =========================
# CAMERA
# =========================
video = cv2.VideoCapture(0)

process_this_frame = True

face_locations = []
face_names = []
face_conf = []

prev_time = 0

# 🔥 Store last unknown face
last_unknown_encoding = None

print("Press Q to quit")

# =========================
# UI DRAW FUNCTION
# =========================
def draw_ui(frame, top, right, bottom, left, name, conf):
    if name == "Unknown":
        color = (0, 0, 255)
    else:
        color = (50, 200, 50)

    cv2.rectangle(frame, (left, top), (right, bottom), color, 3)

    label = f"{name}  {conf:.2f}"
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

    overlay = frame.copy()
    cv2.rectangle(overlay, (left, top - 35), (left + w + 10, top), color, -1)

    alpha = 0.7
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    cv2.putText(frame, label, (left + 5, top - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 2)

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = video.read()
    if not ret:
        break

    frame = cv2.GaussianBlur(frame, (3, 3), 0)

    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    if process_this_frame:
        face_locations = face_recognition.face_locations(rgb_small)
        encodings = face_recognition.face_encodings(rgb_small, face_locations)

        face_names = []
        face_conf = []

        for enc in encodings:
            name = "Unknown"
            confidence = 0

            if len(known_encodings) > 0:
                distances = face_recognition.face_distance(known_encodings, enc)
                best_match_index = np.argmin(distances)

                if distances[best_match_index] < 0.5:
                    name = known_names[best_match_index]
                    confidence = 1 - distances[best_match_index]
                else:
                    last_unknown_encoding = enc  # 🔥 store unknown
            else:
                last_unknown_encoding = enc

            face_names.append(name)
            face_conf.append(confidence)

    process_this_frame = not process_this_frame

    # =========================
    # DRAW UI
    # =========================
    for (top, right, bottom, left), name, conf in zip(face_locations, face_names, face_conf):
        top *= 2
        right *= 2
        bottom *= 2
        left *= 2

        draw_ui(frame, top, right, bottom, left, name, conf)

    # =========================
    # FPS FIXED
    # =========================
    curr_time = time.time()
    diff = curr_time - prev_time
    fps = 0 if diff == 0 else 1 / diff
    prev_time = curr_time

    cv2.putText(frame, f"FPS: {int(fps)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2)

    # =========================
    # UNKNOWN ALERT
    # =========================
    if "Unknown" in face_names:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 255), -1)
        cv2.putText(frame, "⚠️ UNKNOWN DETECTED - Press 'A' to Add",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2)

    # =========================
    # KEY HANDLING
    # =========================
    key = cv2.waitKey(1) & 0xFF

    # 🔥 ADD FACE (FIXED)
    if key == ord('a') and last_unknown_encoding is not None:
        print("\n📸 Capturing face...")
        person_name = input("Enter name: ")

        if person_name not in embedding_store:
            embedding_store[person_name] = []

        embedding_store[person_name].append(last_unknown_encoding)

        with open(EMBEDDINGS_FILE, "wb") as f:
            pickle.dump(embedding_store, f)

        print(f"✅ Added new face: {person_name}")

        # Update instantly
        known_encodings.append(last_unknown_encoding)
        known_names.append(person_name)

        last_unknown_encoding = None

    if key == ord('q'):
        break

    cv2.imshow("Face Recognition (LIVE)", frame)

video.release()
cv2.destroyAllWindows()