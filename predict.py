import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("gesture_model.h5")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    img = cv2.resize(frame, (64,64))
    img = img / 255.0
    img = np.reshape(img, (1,64,64,3))

    pred = model.predict(img)
    gesture = np.argmax(pred)

    cv2.putText(frame, str(gesture), (50,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Gesture", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()