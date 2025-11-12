import cv2
import numpy as np
import os

# Path to dataset folder
dataset_path = 'dataset'
faces = []
labels = []

# Loop through all images in dataset folder
for file_name in os.listdir(dataset_path):
    if not file_name.startswith("user."):
        continue  # skip files not matching expected pattern

    try:
        # Example filename: user.420.1.jpg
        parts = file_name.split('.')
        if len(parts) < 3:
            continue  # skip if filename is too short
        label = int(parts[1])  # Criminal ID

        img_path = os.path.join(dataset_path, file_name)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue  # skip unreadable images

        faces.append(np.array(img, dtype='uint8'))
        labels.append(label)

    except Exception as e:
        print(f"Skipped {file_name}: {e}")

# Create and train LBPH face recognizer
if len(faces) == 0:
    print("❌ No valid face images found in dataset.")
else:
    model = cv2.face.LBPHFaceRecognizer_create()
    model.train(faces, np.array(labels))
    model.save('trainer.yml')
    print("✅ Model trained and saved as 'trainer.yml'")
