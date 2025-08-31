import cv2
import face_recognition
from deepface import DeepFace
import os

# Load known face encodings
known_encodings = []
known_names = []

for filename in os.listdir("known_faces"):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        path = os.path.join("known_faces", filename)
        image = face_recognition.load_image_file(path)
        encodings = face_recognition.face_encodings(image)
        if encodings:
            known_encodings.append(encodings[0])
            known_names.append(os.path.splitext(filename)[0])

# Start webcam
video = cv2.VideoCapture(0)

print("🔐 Face & Emotion Login System Started... Press 'q' to exit.")

while True:
    ret, frame = video.read()
    if not ret:
        continue

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(known_encodings, face_encoding)
        name = "Unknown"

        if True in matches:
            match_index = matches.index(True)
            name = known_names[match_index]

            try:
                result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)

                # DeepFace can return dict or list of dicts depending on version
                if isinstance(result, list):
                    emotion = result[0]['dominant_emotion']
                else:
                    emotion = result['dominant_emotion']

                if emotion in ['happy', 'neutral']:
                    label = f"{name} 😊 [{emotion}] ✅ Access Granted"
                else:
                    label = f"{name} 😐 [{emotion}] ❌ Denied"
            except Exception as e:
                label = f"{name} ❌ Emotion Error ({str(e)})"

        else:
            label = "❌ Unknown Face"

        # Draw rectangle & label
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("Face & Emotion Login", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
