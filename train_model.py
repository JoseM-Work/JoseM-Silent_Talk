import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# --- Configuration ---
# Path to the new dataset you just converted
DATA_PATH = os.path.join('MP_Data_Landmarks')

# Get the list of all actions (A-Z, 0-9) by listing the directories
actions = np.array(sorted(os.listdir(DATA_PATH)))
print("Detected actions:", actions) 

# Sequence length - must match the value used during data conversion
SEQUENCE_LENGTH = 30

# Create a mapping from action name to a numerical label
label_map = {label: num for num, label in enumerate(actions)}

# --- Load Data ---
sequences, labels = [], []
print("Loading data from .npy files...")

# Loop through each action folder
for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    
    # Get all subdirectories (each represents a sequence)
    seq_folders = [f for f in os.listdir(action_path) if os.path.isdir(os.path.join(action_path, f))]
    
    # Loop through each sequence folder
    for seq_folder in seq_folders:
        seq_path = os.path.join(action_path, seq_folder)
        try:
            # Load all frame files in the sequence folder
            frame_files = sorted([f for f in os.listdir(seq_path) if f.endswith('.npy')],
                               key=lambda x: int(os.path.splitext(x)[0]))
            
            # Load each frame and build the sequence
            frames = []
            for frame_file in frame_files:
                frame_path = os.path.join(seq_path, frame_file)
                frame_data = np.load(frame_path)
                frames.append(frame_data)
            
            # Convert to numpy array
            sequence = np.array(frames)
            
            # Ensure the loaded sequence has the correct length
            if sequence.shape[0] == SEQUENCE_LENGTH:
                sequences.append(sequence)
                labels.append(label_map[action])
            else:
                print(f"Warning: Skipping sequence '{seq_folder}' in '{action}' - expected {SEQUENCE_LENGTH} frames, got {sequence.shape[0]}")
        except Exception as e:
            print(f"Error loading sequence {seq_folder} in {action}: {e}")

# Check if data was loaded successfully
if len(sequences) == 0 or len(labels) == 0:
    print("Error: No data loaded. Please check your DATA_PATH and folder structure.")
    print(f"Number of sequences loaded: {len(sequences)}")
    print(f"Number of labels loaded: {len(labels)}")
    print(f"\nPlease ensure:")
    print(f"1. The folder '{DATA_PATH}' exists")
    print(f"2. It contains action subfolders with .npy files")
    print(f"3. The .npy files have the correct sequence length of {SEQUENCE_LENGTH}")
    exit()

# Convert lists to NumPy arrays
X = np.array(sequences)
y = to_categorical(labels).astype(int)

print(f"\nSuccessfully loaded {len(sequences)} sequences.")
print(f"X shape: {X.shape}, y shape: {y.shape}")

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05, random_state=42)

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")

# --- Model Definition ---
# The input shape is now based on the 126 keypoints from only the hands (21 * 3 for each hand)
model = Sequential()
model.add(Input(shape=(SEQUENCE_LENGTH, 126)))
model.add(LSTM(128, return_sequences=True, activation='relu'))
model.add(LSTM(64, return_sequences=False, activation='relu'))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(actions.shape[0], activation='softmax'))

# --- Compile and Fit ---
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['categorical_accuracy'])

try:
    print("\nStarting model training...")
    # The model.fit() call is now correctly inside the try block
    model.fit(X_train, y_train, epochs=200, callbacks=[tf.keras.callbacks.TensorBoard(log_dir='./logs')])
except Exception as e:
    print("\n--- DETAILED ERROR TRACEBACK ---")
    print("An error occurred during model fitting. The full details are below:")
    print(e)
    print("\n--- END OF TRACEBACK ---")

# --- Evaluate Model Performance ---
print("\nEvaluating model performance on the test data...")
try:
    loss, accuracy = model.evaluate(X_test, y_test, verbose=1)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
except Exception as e:
    print("\n--- ERROR DURING EVALUATION ---")
    print("An error occurred during model evaluation. The full details are below:")
    print(e)
    print("\n--- END OF TRACEBACK ---")

# --- Save Model ---
model_save_path = os.path.join('models', 'action_recognition_model.keras')
os.makedirs('models', exist_ok=True) # Ensure the 'models' directory exists
model.save(model_save_path)
print(f"\nModel saved successfully to: {model_save_path}")
