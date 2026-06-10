import cv2
import numpy as np
from tensorflow.keras.models import load_model
import time


model = load_model("mobilenetv2_FER2013_85acc.h5")


emotions = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise']
colors = {
    'Angry': (0,0,255),
    'Disgust': (0,128,0),
    'Fear': (128,0,128),
    'Happy': (0,255,255),
    'Neutral': (255,255,255),
    'Sad': (255,0,0),
    'Surprise': (0,255,0)
}


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

locked_emotion = None
lock_start_time = 0
LOCK_DURATION = 5       
CONFIDENCE_THRESHOLD = 0.6  


def preprocess_face(face_img):
    face_img = cv2.resize(face_img, (96, 96))
    face_img = face_img.astype("float32") / 255.0
    return np.expand_dims(face_img, axis=0)


cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255,0,0), 2)

        face = frame[y:y+h, x:x+w]
        if face.size == 0:
            continue

        face_input = preprocess_face(face)
        preds = model.predict(face_input, verbose=0)[0]
        predicted_emotion = emotions[np.argmax(preds)]
        confidence = preds[np.argmax(preds)]

        current_time = time.time()

        
        if locked_emotion is None:
            locked_emotion = predicted_emotion
            lock_start_time = current_time
        elif current_time - lock_start_time > LOCK_DURATION:
            if confidence >= CONFIDENCE_THRESHOLD:
                locked_emotion = predicted_emotion
                lock_start_time = current_time
            
        box_color = colors.get(locked_emotion, (0,255,0))
        cv2.putText(frame, f"{locked_emotion} ({int(confidence*100)}%)", 
                    (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, box_color, 2)

    cv2.imshow("Emotion Recognition - 10s Lock + Confidence", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
