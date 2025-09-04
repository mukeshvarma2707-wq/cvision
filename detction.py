import cv2

from deepface import DeepFace

# Load pre-trained Haar cascade for face detection
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')


# Start video capture from webcam (0 is default camera)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the grayscale frame
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Extract face ROI
        face_img = frame[y:y+h, x:x+w]

        # Use DeepFace to analyze emotions on the face ROI
        result = DeepFace.analyze(face_img, actions=['emotion'], enforce_detection=False)

        # Get the dominant emotion
        dominant_emotion = result[0]['dominant_emotion']
        emotion_scores = result[0]['emotion']

        # Draw rectangle around the face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        # Prepare text to show (dominant emotion and intensity)
        text = f"{dominant_emotion}"
        cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36,255,12), 2)

        # Optionally, show intensity levels of emotions near face
        y0 = y + h + 20
        for idx, (emotion_name, score) in enumerate(emotion_scores.items()):
            cv2.putText(frame, f"{emotion_name}: {int(score)}%", (x, y0 + idx*20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Show the frame with emotion labels
    cv2.imshow('Real-time Facial Emotion Detection', frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release video capture and close windows
cap.release()
cv2.destroyAllWindows()
