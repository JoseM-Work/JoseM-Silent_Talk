import streamlit as st
import os
import cv2
import numpy as np
import mediapipe as mp

st.set_page_config(page_title="Silent Talk - Dataset Recorder", page_icon="🎥", layout="wide")

# --- MediaPipe setup ---
mp_holistic = mp.solutions.holistic  # type: ignore
mp_drawing = mp.solutions.drawing_utils  # type: ignore

# --- Helper: Extract keypoints ---
def extract_keypoints(results):
    lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21*3)
    rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21*3)
    return np.concatenate([lh, rh])

# --- Dataset base path ---
DATA_PATH = os.path.join('MP_Data_Landmarks')
os.makedirs(DATA_PATH, exist_ok=True)

st.title("🎥 Silent Talk Dataset Recorder")
st.write("Record **Indian Sign Language alphabets and numbers** by capturing MediaPipe landmarks.")

# --- User input ---
label = st.text_input("✋ Enter label (e.g. A, B, 1, 2, Hello):").strip()
num_sequences = st.number_input("📸 Number of sequences per label:", min_value=1, value=30)
sequence_length = st.number_input("🎞 Frames per sequence:", min_value=10, value=30)
record_button = st.button("🎬 Start Recording")

# --- Start recording landmarks ---
if record_button:
    if label == "":
        st.error("Please enter a label name first!")
    else:
        label_path = os.path.join(DATA_PATH, label)
        os.makedirs(label_path, exist_ok=True)
        st.success(f"📁 Folder created for label: {label}")

        cap = cv2.VideoCapture(0)
        stframe = st.empty()

        with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
            for sequence in range(num_sequences):
                st.info(f"Recording sequence {sequence+1}/{num_sequences} for label '{label}'")
                seq_path = os.path.join(label_path, f"seq_{sequence}")
                os.makedirs(seq_path, exist_ok=True)

                for frame_num in range(sequence_length):
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Camera not found or stopped.")
                        break

                    # Recolor and process
                    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image.flags.writeable = False
                    results = holistic.process(image)
                    image.flags.writeable = True
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                    # Draw landmarks
                    mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
                    mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

                    # Extract and save keypoints
                    keypoints = extract_keypoints(results)
                    npy_path = os.path.join(seq_path, f"{frame_num}.npy")
                    np.save(npy_path, keypoints)

                    # Display
                    cv2.putText(image, f'Label: {label} | Seq: {sequence+1}/{num_sequences} | Frame: {frame_num+1}/{sequence_length}',
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
                    stframe.image(image, channels="BGR", use_container_width=True)

            cap.release()
        st.success(f"✅ Finished recording for label '{label}'!")
