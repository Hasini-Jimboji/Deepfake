import cv2
import os
import numpy as np

IMAGE_FOLDER = "image_input"

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def is_morphed_face(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # No face → suspicious
    if len(faces) == 0:
        return "Fake"

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        # Surrounding skin region (expanded box)
        pad = 20
        y1 = max(0, y - pad)
        y2 = min(gray.shape[0], y + h + pad)
        x1 = max(0, x - pad)
        x2 = min(gray.shape[1], x + w + pad)

        context = gray[y1:y2, x1:x2]

        face_std = np.std(face)
        context_std = np.std(context)

        # Texture inconsistency → face swap
        if abs(face_std - context_std) > 15:
            return "Fake"

    return "Real"


results = {}

for img_name in os.listdir(IMAGE_FOLDER):
    img_path = os.path.join(IMAGE_FOLDER, img_name)

    prediction = is_morphed_face(img_path)

    results[img_name] = {
        "prediction": prediction
    }


print(results)