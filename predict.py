import cv2
import cv2
import numpy as np
import os
import tensorflow as tf
import mediapipe as mp

# ---- 1. SETUP AND MODEL LOADING ----

# Path to the trained model file
MODEL_PATH = os.path.join('models', 'action_recognition_model.keras')

# Path to the data directory to get the list of actions
# This ensures consistency with the training data
DATA_PATH = os.path.join('MP_Data_Landmarks')

# Check if the model file exists
if not os.path.exists(MODEL_PATH):
    print(f"Error: Model file not found at '{MODEL_PATH}'.")
    print("Please make sure you have successfully run the training script and the model is saved.")
    exit()

# Load the trained Keras model
try:
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)  # type: ignore
    # Recompile with current environment settings
    model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# List of actions (labels) the model was trained on
# This must match the actions used during data conversion and training
actions = np.array(sorted(os.listdir(DATA_PATH)))

# Sequence length - must match the value used during data conversion and training
SEQUENCE_LENGTH = 30

# ---- 2. MEDIAPIPE SETUP ----

# Initialize MediaPipe Holistic solution for real-time keypoint detection
mp_holistic = mp.solutions.holistic  # type: ignore
mp_drawing = mp.solutions.drawing_utils  # type: ignore


# Helper function to extract only hand keypoints from MediaPipe results
def extract_keypoints(results):
    """
    Extracts only the hand keypoints from the MediaPipe Holistic model results.
    If a hand is not detected, an array of zeros is used as a placeholder.
    """
    lh = np.array([[res.x, res.y, res.z] for res in
                   results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)
    rh = np.array([[res.x, res.y, res.z] for res in
                   results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(
        21 * 3)
    return np.concatenate([lh, rh])


# ---- 3. REAL-TIME PREDICTION LOOP ----

# Set up the webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Initialize variables for the prediction loop
sequence = []  # Stores the last SEQUENCE_LENGTH keypoint frames
sentence = []  # Stores the sequence of predicted words
threshold = 0.8  # Confidence threshold for a prediction to be displayed

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        # Read the current frame from the webcam
        ret, frame = cap.read()
        if not ret:
            break

        # Convert the frame to RGB for MediaPipe processing
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False

        # Make detections
        results = holistic.process(image)

        # Draw landmarks on the frame for visualization
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Draw landmarks only for the hands (as per the model)
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

        # Extract the keypoints and add them to the sequence
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-SEQUENCE_LENGTH:]  # Keep only the last SEQUENCE_LENGTH frames

        # Check if the sequence is long enough to make a prediction
        if len(sequence) == SEQUENCE_LENGTH:
            # Make a prediction using the loaded model
            res = model.predict(np.expand_dims(sequence, axis=0))[0]

            # Get the predicted action with the highest confidence
            predicted_action = actions[np.argmax(res)]

            # Display the prediction on the screen if confidence is above the threshold
            if res[np.argmax(res)] > threshold:
                if len(sentence) > 0:
                    if predicted_action != sentence[-1]:
                        sentence.append(predicted_action)
                else:
                    sentence.append(predicted_action)

            # Limit the size of the sentence displayed
            if len(sentence) > 5:
                sentence = sentence[-5:]

        # Display the predicted text on the frame
        cv2.putText(image, ' '.join(sentence), (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        # Display the output frame
        cv2.imshow('OpenCV Feed', image)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    # Clean up and release resources
    cap.release()
    cv2.destroyAllWindows()
