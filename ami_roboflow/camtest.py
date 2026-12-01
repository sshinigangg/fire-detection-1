import cv2

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("Error: Cannot access webcam.")
    exit()

print("Webcam connected successfully!")
print("Press Q to exit.")

while True:
    ok, frame = camera.read()
    if not ok:
        print("Error: Cannot read frame.")
        break
    cv2.imshow("Camera Test", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()