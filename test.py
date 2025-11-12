import cv2
import numpy as np
import pandas as pd

# Load face classifier and model
face_classifier = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
model = cv2.face.LBPHFaceRecognizer_create()
model.read('trainer.yml')

# Load criminal records
records = pd.read_csv('criminal_records.csv')

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 300))

        label, confidence = model.predict(face)
        confidence_text = f"{round(100 - confidence, 2)}%"

        if confidence < 70:
            data = records[records["ID"] == label]
            if not data.empty:
                name = data.iloc[0]["Name"]
                crime = data.iloc[0]["Crime"]
                date = data.iloc[0]["Date"]
                status = data.iloc[0]["Status"]

                info = f"ID: {label}, Name: {name}, Crime: {crime}, Date: {date}, Status: {status}"
            else:
                info = f"ID: {label} (No record found)"
        else:
            info = "Unknown"

        # Display rectangle and info
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(frame, info, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    cv2.imshow("Criminal Identification System", frame)
    if cv2.waitKey(1) == 13:  # Enter to exit
        break

cap.release()
cv2.destroyAllWindows()
