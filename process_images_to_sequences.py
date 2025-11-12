import os
import cv2
import numpy as np
import mediapipe as mp

# ---- 1. SETUP PATHS AND VARIABLES ----

DATA_PATH = os.path.join('datasets/data')  # CHANGE THIS PATH

# Path where the converted .npy files will be saved
OUTPUT_PATH = os.path.join('MP_Data_Images')

# The alphabet letters and numbers to process.
ACTIONS = np.array(['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M',
                    'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
                     '1', '2', '3', '4', '5', '6', '7', '8', '9'])

# The number of images to group together to form a single "sequence" or "video".
SEQUENCE_LENGTH = 30

# ---- 2. INITIALIZE MEDIAPIPE SOLUTIONS ----

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def extract_keypoints(results):
    """
    Extracts only the hand keypoints from the MediaPipe Holistic model results.
    Each landmark (left hand, right hand) is flattened into a single array.
    If a hand is not detected, an array of zeros is used as a placeholder.
    """
    # Only get keypoints for the left and right hands
    lh = np.array([[res.x, res.y, res.z] for res in
                   results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)
    rh = np.array([[res.x, res.y, res.z] for res in
                   results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(
        21 * 3)
    return np.concatenate([lh, rh])


# ---- 3. PROCESS IMAGES INTO SEQUENCES ----

# Create the output directory structure
if not os.path.exists(OUTPUT_PATH):
    os.makedirs(OUTPUT_PATH)
for action in ACTIONS:
    os.makedirs(os.path.join(OUTPUT_PATH, action), exist_ok=True)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    # Loop through each sign (action) in the list
    for action_idx, action in enumerate(ACTIONS):
        # Get a list of all image file names for the current action
        image_files = sorted(os.listdir(os.path.join(DATA_PATH, action)))

        # Shuffle the list to create diverse sequences
        np.random.shuffle(image_files)

        # Loop through the images in groups of SEQUENCE_LENGTH to create each sequence
        for sequence_idx in range(0, len(image_files), SEQUENCE_LENGTH):
            sequence_images = image_files[sequence_idx:sequence_idx + SEQUENCE_LENGTH]

            # Skip if there aren't enough images to form a full sequence
            if len(sequence_images) < SEQUENCE_LENGTH:
                print(f"Skipping incomplete sequence for '{action}' at index {sequence_idx}")
                continue

            sequence_data = []

            print(f"Generating sequence {sequence_idx // SEQUENCE_LENGTH + 1} for action '{action}'...")

            # Process each image in the current sequence
            for image_file in sequence_images:
                image_path = os.path.join(DATA_PATH, action, image_file)
                image = cv2.imread(image_path)

                # Convert the image from BGR to RGB
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                # Make a copy of the image to draw on
                image.flags.writeable = False

                # Make detections with MediaPipe
                results = holistic.process(image)

                # Extract keypoints and append to the sequence data
                keypoints = extract_keypoints(results)
                sequence_data.append(keypoints)

            # Convert the sequence list to a numpy array
            sequence_data = np.array(sequence_data)

            # Save the sequence to a .npy file
            npy_path = os.path.join(OUTPUT_PATH, action, str(sequence_idx // SEQUENCE_LENGTH))
            np.save(npy_path, sequence_data)

print("\nData conversion complete! Your sequences are saved as .npy files in the 'MP_Data_Images' folder.")
