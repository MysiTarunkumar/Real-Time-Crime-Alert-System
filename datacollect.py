import cv2
import os

def face_extractor(img):
    face_classifier = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        return None
    for (x, y, w, h) in faces:
        return img[y:y+h, x:x+w]

face_id = input("Enter your Criminal ID: ")
cap = cv2.VideoCapture(0)
count = 0

if not os.path.exists("dataset"):
    os.makedirs("dataset")

while True:
    ret, frame = cap.read()
    face = face_extractor(frame)
    
    if face is not None:
        count += 1
        face = cv2.resize(face, (200, 200))
        file_path = f"dataset/user.{face_id}.{count}.jpg"
        cv2.imwrite(file_path, face)
        
        cv2.putText(frame, f"Sample {count}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.rectangle(frame, (0, 0), (640, 480), (0, 255, 0), 2)
    else:
        cv2.putText(frame, "Face Not Found", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Capturing Face", frame)

    if cv2.waitKey(1) == 13 or count == 100:
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Face sample collection complete.")
