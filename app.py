import streamlit as st
import cv2
import mediapipe as mp
import numpy as np


# --- Streamlit page Configuration ---

st.set_page_config(
    page_title="Silent Talk",
    page_icon="👋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -- Title and Introduction ---
st.title("👋 Silent Talk: Sign Language to Text Converter")
st.markdown("""This application aims to convert sign language gestures into text and speech in real-time.""")


# --- Webcam Feed Section ---
st.header("Live Webcam Feed")

#Create an empty placeholder for the video feed
FRAME_WINDOW = st.image([], use_container_width=True)

#Intializing MediaPipe Solutions
#Drawing utilities for visualizing landmarks
mp_drawing = mp.solutions.drawing_utils

#hand detection model
mp_hands = mp.solutions.hands

#holistic model for broader body/face landmarks
mp_holistic = mp.solutions.holistic

#Sidebar for controls 
st.sidebar.title("App Controls")

run_webcam = st.sidebar.checkbox("Run Webcam", value=False, key='run_webcam_control')
if not run_webcam:
    st.sidebar.warning("Webcam is OFF. Check the checkbox to start the feed.")

st.sidebar.markdown("---")
st.sidebar.header("MediaPipe Settings")
min_detection_confidence = st.sidebar.slider("Min Detection Confidence", 0.0, 1.0, 0.5, 0.05)
min_tracking_confidence = st.sidebar.slider(" Min tracking Confidence", 0.0, 1.0, 0.5, 0.05)
# max_num_hands = st.sidebar.slider("Max Hands", 1, 4, 2) For mp_hands directly


# -- Main Application logic --
if run_webcam:
    #initialize webcam
    cap = cv2.VideoCapture(0) # 0 for default webcam

    if not cap.isOpened():
        st.error("Error: Could not open webcam. Please ensure it's not in use bu another application or permissions are granted.")
        st.session_state.run_webcam_control = False
    else:
        st.info("Webcam started. Performing hand detection")

    
        #Intialize MediaPipe Hand/ Holistic models
        with mp_hands.Hands(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            max_num_hands=2
        ) as hands:
            st.info("Webcam started. Performing hand detection")
            while st.session_state.run_webcam_control and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.warning("Failed to grab frame from webcam. please check your camera")
                    st.session_state.run_webcam_control = False
                    break

                #Flip frame horizontally for a mirrored view
                frame = cv2.flip(frame, 1)

                #Convert the frame to  RGB as MediaPipe requires RGB input
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                #make detections using mediaPipe hands
                results = hands.process(frame_rgb)

                #Draw hand landmarks on the frame
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            image=frame_rgb,
                            landmark_list=hand_landmarks,
                            connections=mp_hands.HAND_CONNECTIONS,
                            landmark_drawing_spec=mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2), #Red dots
                            connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2) #Green lines 
                        )


                #Update the Streamlit image placeholder with the processed frame
                FRAME_WINDOW.image(frame_rgb)

                # Small delay to prevent buring CPU
                # cv2.waitkey(1)

            #After the loop breaks (either webcam stpped or error)
            cap.release()
            if not st.session_state.run_webcam_control: # To check if it was stopped by the user or error
                st.success("Webcam stream ended.")


else:
    st.info("Webcam not started. Click 'Start Webcam' in the sidebar to begin.")


# --- Footer ---

st.markdown("---")
st.markdown("Developed for Silent Talk project.")
