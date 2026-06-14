import cv2
import os

label = 3 # CHANGE THIS (0,1,2,3)

path = f"dataset/train/{label}"

if not os.path.exists(path):
    os.makedirs(path)

cap = cv2.VideoCapture(0)
count = 0

while True:
    ret, frame = cap.read()
    cv2.imshow("Frame", frame)

    key = cv2.waitKey(1)

    if key == ord('s'):
        cv2.imwrite(f"{path}/{count}.jpg", frame)
        print("Saved", count)
        count += 1

    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()