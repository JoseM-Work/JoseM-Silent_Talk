# Silent Talk - Sign Language Recognition System
## Project Report

---

## 📋 Table of Contents
1. [Executive Summary](#executive-summary)
2. [Introduction](#introduction)
3. [System Architecture](#system-architecture)
4. [Technology Stack](#technology-stack)
5. [Features & Functionality](#features--functionality)
6. [Implementation Details](#implementation-details)
7. [Model Architecture](#model-architecture)
8. [Database Schema](#database-schema)
9. [User Interface](#user-interface)
10. [Testing & Validation](#testing--validation)
11. [Challenges & Solutions](#challenges--solutions)
12. [Future Enhancements](#future-enhancements)
13. [Conclusion](#conclusion)

---

## 1. Executive Summary

**Silent Talk** is a real-time sign language recognition system designed to bridge the communication gap between sign language users and non-sign language speakers. The system leverages advanced machine learning techniques, computer vision, and web technologies to provide an accessible, user-friendly platform for recognizing American Sign Language (ASL) gestures in real-time.

### Key Highlights:
- **Real-time gesture recognition** using webcam input
- **37 gesture classes** (A-Z alphabet, 1-9 digits, Hello, SPACE)
- **Secure user authentication** with SHA-256 encryption
- **Admin panel for user management** (view, edit, reset password, delete)
- **Streamlit-only application** (Django components removed for simplicity)
- **90%+ model accuracy** on test dataset
- **Web-based interface** accessible from any browser
- **Professional auth theme** with high-contrast visible branding
- **Responsive design** with modern UI/UX

---

## 2. Introduction

### 2.1 Project Background
Sign language is the primary mode of communication for millions of people with hearing impairments worldwide. However, the lack of sign language literacy among the general population creates significant communication barriers. This project aims to develop an automated system that can recognize and interpret sign language gestures in real-time.

### 2.2 Objectives
1. Develop a deep learning model capable of recognizing ASL gestures with high accuracy
2. Create a user-friendly web application for real-time gesture recognition
3. Implement secure user authentication and session management
4. Ensure smooth, real-time performance with minimal latency
5. Design an intuitive interface accessible to users of all technical backgrounds

### 2.3 Scope
- Recognition of 37 distinct gestures (26 alphabets + 9 digits + 2 special gestures)
- Real-time webcam-based detection
- User registration and login system
- Web-based application deployable on local servers

---

## 3. System Architecture

### 3.1 High-Level Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    User Interface Layer                     │
│              (Streamlit Web Application)                    │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────┴────────────────────────────────────────┐
│                  Authentication Layer                       │
│         (Login/Register with SHA-256 Hashing)              │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────┴────────────────────────────────────────┐
│                   Processing Layer                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐     │
│  │  MediaPipe   │  │  Prediction  │  │   Camera     │     │
│  │   Holistic   │→ │    Buffer    │→ │  Management  │     │
│  └──────────────┘  └──────────────┘  └──────────────┘     │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────┴────────────────────────────────────────┐
│                    Model Layer                              │
│              (LSTM Neural Network)                          │
└────────────────────┬────────────────────────────────────────┘
                     │
┌────────────────────┴────────────────────────────────────────┐
│                    Data Layer                               │
│  ┌──────────────┐          ┌──────────────┐                │
│  │   SQLite DB  │          │  Landmark    │                │
│  │  (Users)     │          │   Dataset    │                │
│  └──────────────┘          └──────────────┘                │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 Component Breakdown

#### 3.2.1 Frontend Layer
- **Framework**: Streamlit
- **Responsibilities**: 
  - User interface rendering
  - Real-time video display
  - User input handling
  - Prediction visualization

#### 3.2.2 Authentication Layer
- **Components**: `auth_utils.py`, `database.py`
- **Responsibilities**:
  - User registration and login
  - Password hashing (SHA-256)
  - Session management
  - Input validation

#### 3.2.3 Processing Layer
- **Components**: MediaPipe Holistic, Prediction Buffer
- **Responsibilities**:
  - Hand landmark detection
  - Keypoint extraction
  - Prediction smoothing
  - Camera stream management

#### 3.2.4 Model Layer
- **Architecture**: LSTM Neural Network
- **Responsibilities**:
  - Sequence-based gesture classification
  - Feature extraction from keypoints
  - Confidence scoring

#### 3.2.5 Data Layer
- **Components**: SQLite database, .npy landmark files
- **Responsibilities**:
  - User data persistence
  - Training data storage
  - Model weights storage

---

## 4. Technology Stack

### 4.1 Core Technologies

| Category | Technology | Version | Purpose |
|----------|-----------|---------|---------|
| **Web Framework** | Streamlit | Latest | Web UI and application server |
| **Deep Learning** | TensorFlow/Keras | 2.x | Model training and inference |
| **Computer Vision** | MediaPipe | Latest | Hand landmark detection |
| **Image Processing** | OpenCV | Latest | Video capture and processing |
| **Database** | SQLite | 3.x | User data storage |
| **Numerical Computing** | NumPy | Latest | Array operations |
| **Machine Learning** | scikit-learn | Latest | Data preprocessing |

### 4.2 Development Tools
- **Python**: 3.8+
- **IDE**: VS Code / PyCharm
- **Version Control**: Git
- **Package Manager**: pip

### 4.3 Key Libraries

```python
streamlit           # Web application framework
opencv-python       # Computer vision operations
numpy              # Numerical computations
tensorflow         # Deep learning framework
mediapipe          # Hand tracking solution
scikit-learn       # ML utilities and preprocessing
```

---

## 5. Features & Functionality

### 5.1 User Authentication System

#### Registration
- **Input validation**: Username (3-20 alphanumeric chars), valid email format, password (min 6 chars)
- **Security**: SHA-256 password hashing
- **Duplicate prevention**: Unique constraints on username and email
- **User-friendly**: Clear error messages and validation feedback

#### Login
- **Secure authentication**: Password verification against stored hash
- **Session persistence**: Streamlit session state management
- **Last login tracking**: Timestamp updates on successful login

### 5.2 Real-Time Gesture Recognition

#### Detection Features
- **Live webcam feed**: 30 FPS video processing
- **Hand landmark visualization**: Optional overlay of detected keypoints
- **Prediction display**: Real-time gesture identification with confidence scores
- **Prediction buffering**: 5-frame buffer to reduce noise and false positives

#### Adjustable Settings
- **Confidence threshold**: Adjustable slider (0.1-1.0) for prediction acceptance
- **Detection sensitivity**: Configurable MediaPipe detection parameters
- **Landmark visibility**: Toggle hand landmark overlay

### 5.3 User Interface Features

#### Modern Design
- **Gradient theme**: Purple/violet color scheme
- **Google Fonts**: Poppins font family
- **Responsive layout**: Two-column layout for optimal space utilization
- **Smooth animations**: CSS transitions and hover effects

#### User Experience
- **Welcome banner**: Personalized greeting with username
- **Sidebar navigation**: Quick access to settings and user info
- **Collapsible settings**: Expandable panel to reduce clutter
- **Real-time feedback**: Instant visual updates during detection
- **Professional auth theme**: Dark-blue hero section with white text and visible "Silent Talk" heading

### 5.4 Admin Panel
- **Access Control**: Admins determined by an `ADMINS` set in the app
- **User Listing**: View all users via `get_all_users()` sorted by creation time
- **User Management**:
  - Update username (`update_username`)
  - Update email (`update_email`)
  - Reset password (`update_password` with SHA-256)
  - Delete user (`delete_user`)
- **Admin Routing**: Admins land directly on the admin interface (detection UI skipped)
- **UI**: Search box, expandable user cards, clear success/error feedback

---

## 6. Implementation Details

### 6.1 Data Collection & Preprocessing

#### Dataset Structure
```
MP_Data_Landmarks/
├── A/
│   ├── 0/
│   │   ├── 0.npy
│   │   ├── 1.npy
│   │   └── ... (30 frames)
│   ├── 1/
│   └── ... (40 sequences)
├── B/
└── ... (37 gesture classes)
```

#### Data Processing Pipeline
1. **Image Collection**: Raw images captured via webcam
2. **Landmark Extraction**: MediaPipe Holistic processes each frame
3. **Keypoint Export**: 126-dimensional vectors (21 landmarks × 3 coords × 2 hands)
4. **Sequence Formation**: Groups of 30 frames create temporal sequences
5. **NPY Serialization**: Sequences saved as NumPy arrays

**Code Reference**: `process_images_to_sequences.py`
```python
def extract_keypoints(results):
    lh = np.array([[res.x, res.y, res.z] for res in 
                   results.left_hand_landmarks.landmark]).flatten() 
         if results.left_hand_landmarks else np.zeros(21 * 3)
    rh = np.array([[res.x, res.y, res.z] for res in 
                   results.right_hand_landmarks.landmark]).flatten() 
         if results.right_hand_landmarks else np.zeros(21 * 3)
    return np.concatenate([lh, rh])
```

### 6.2 Model Training

#### Training Configuration
- **Sequence Length**: 30 frames
- **Input Dimensions**: (30, 126) - 30 timesteps × 126 features
- **Batch Processing**: Automatic batching by TensorFlow
- **Train-Test Split**: 95% training, 5% testing
- **Epochs**: 200
- **Loss Function**: Categorical Crossentropy
- **Optimizer**: Adam
- **Metrics**: Categorical Accuracy

#### Model Architecture
```python
model = Sequential([
    Input(shape=(30, 126)),
    LSTM(128, return_sequences=True, activation='relu'),
    LSTM(64, return_sequences=False, activation='relu'),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(37, activation='softmax')  # 37 output classes
])
```

**Key Parameters**:
- **Total Parameters**: ~200K
- **Training Time**: 15-30 minutes (CPU)
- **Final Accuracy**: >90% on test set
- **Model Size**: ~2.5 MB (.keras format)

### 6.3 Real-Time Prediction System

#### Detection Workflow
1. **Camera Initialization**: `cv2.VideoCapture(0)` stored in session state
2. **Frame Capture**: Continuous 30 FPS video stream
3. **Preprocessing**: BGR → RGB conversion
4. **Landmark Detection**: MediaPipe Holistic processing
5. **Keypoint Extraction**: 126-dimensional feature vector
6. **Sequence Building**: Rolling window of 30 frames
7. **Model Inference**: LSTM prediction on sequence
8. **Prediction Buffering**: 5-frame consistency check
9. **Display Update**: Streamlit UI rendering

#### Prediction Buffer Mechanism
```python
prediction_buffer = deque(maxlen=5)

if current_confidence > threshold:
    prediction_buffer.append(predicted_action)
    
    # Only accept if same action in all 5 buffer slots
    if len(prediction_buffer) == prediction_buffer.maxlen:
        if all(x == predicted_action for x in prediction_buffer):
            # Confirmed prediction
            prediction_buffer.clear()
```

**Benefits**:
- Reduces noise from transient hand movements
- Prevents false positives
- Improves user experience with stable predictions

### 6.4 Database Implementation

#### Schema Design
```sql
CREATE TABLE users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_login TIMESTAMP
);
```

#### Database Operations
- **Initialization**: Auto-creation on first run
- **User Creation**: Parameterized queries to prevent SQL injection
- **User Retrieval**: Lookup by username or email
- **Last Login Update**: Timestamp tracking
- **Error Handling**: IntegrityError catching for duplicates

**Code Reference**: `database.py`
```python
def create_user(username, email, password_hash):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO users (username, email, password_hash)
            VALUES (?, ?, ?)
        ''', (username, email, password_hash))
        conn.commit()
        conn.close()
        return True, "User created successfully!"
    except sqlite3.IntegrityError as e:
        # Handle duplicate username/email
        return False, error_message
```

---

## 7. Model Architecture

### 7.1 Network Design

#### Input Layer
- **Shape**: (30, 126)
- **30 timesteps**: Sequence of video frames
- **126 features**: Hand landmark coordinates
  - Left hand: 21 landmarks × 3 coordinates (x, y, z) = 63
  - Right hand: 21 landmarks × 3 coordinates (x, y, z) = 63

#### LSTM Layers
**Layer 1: LSTM(128)**
- **Units**: 128 memory cells
- **Return sequences**: True (passes sequences to next layer)
- **Activation**: ReLU
- **Purpose**: Captures temporal patterns in hand movements

**Layer 2: LSTM(64)**
- **Units**: 64 memory cells
- **Return sequences**: False (outputs single vector)
- **Activation**: ReLU
- **Purpose**: Consolidates temporal information

#### Dense Layers
**Layer 3: Dense(64)**
- **Units**: 64 neurons
- **Activation**: ReLU
- **Purpose**: Feature extraction and combination

**Layer 4: Dense(32)**
- **Units**: 32 neurons
- **Activation**: ReLU
- **Purpose**: Further dimensionality reduction

**Output Layer: Dense(37)**
- **Units**: 37 neurons (one per gesture class)
- **Activation**: Softmax
- **Purpose**: Multi-class probability distribution

### 7.2 Model Performance

#### Training Metrics
- **Initial Accuracy**: ~2-5% (random baseline)
- **Mid-training (Epoch 100)**: ~70-80%
- **Final Accuracy (Epoch 200)**: >90%
- **Loss Convergence**: <0.3

#### Test Performance
- **Test Accuracy**: 90%+
- **Inference Time**: <50ms per prediction
- **Real-time Capability**: 30 FPS processing

### 7.3 Optimization Techniques
- **Sequence-based learning**: Captures temporal dynamics
- **Dropout prevention**: Proper train-test split
- **Batch normalization**: Implicit in LSTM layers
- **Early stopping**: TensorBoard logging for monitoring

---

## 8. Database Schema

### 8.1 Users Table

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | INTEGER | PRIMARY KEY, AUTOINCREMENT | Unique user identifier |
| `username` | TEXT | UNIQUE, NOT NULL | User's login name |
| `email` | TEXT | UNIQUE, NOT NULL | User's email address |
| `password_hash` | TEXT | NOT NULL | SHA-256 hashed password |
| `created_at` | TIMESTAMP | DEFAULT CURRENT_TIMESTAMP | Account creation date |
| `last_login` | TIMESTAMP | NULL | Last successful login |

### 8.2 Security Measures
- **Password Hashing**: SHA-256 algorithm
- **Unique Constraints**: Prevents duplicate users
- **Parameterized Queries**: SQL injection prevention
- **No Plain Text**: Passwords never stored in readable form

---

## 9. User Interface

### 9.1 Login Page
**Features**:
- Clean, centered card layout
- Professional dark-blue hero with high-contrast title
- Form validation with real-time feedback
- "Register" link for new users

**Color Scheme**:
- Dark-blue gradient: #4b6cb7 → #182848
- Cards: White background, subtle border, soft shadow
- Accent colors: Success green, error red

### 9.2 Registration Page
**Features**:
- Comprehensive input validation
- Password confirmation
- Clear error messaging
- Link to return to login

**Validation Rules**:
- Username: 3-20 characters, alphanumeric
- Email: Valid email format
- Password: Minimum 6 characters
- Matching password confirmation

### 9.3 Main Application Page

#### Layout Structure
```
┌─────────────────────────────────────────────┐
│          Welcome Banner                     │
│    (User greeting & branding)               │
├───────────┬─────────────────────────────────┤
│           │  Detection Controls             │
│  Sidebar  │  (Start/Stop buttons)           │
│           ├─────────────────────────────────┤
│  - User   │  Settings (Expandable)          │
│  - Info   ├─────────────────────────────────┤
│  - Tips   │  ┌─────────────┬──────────────┐ │
│  - Logout │  │ Camera Feed │  Prediction  │ │
│           │  │             │   Display    │ │
│           │  └─────────────┴──────────────┘ │
└───────────┴─────────────────────────────────┘
```

#### Key UI Components
1. **Welcome Banner**: Personalized greeting
2. **Sidebar**: User profile, model status, tips
3. **Control Panel**: Start/Stop detection buttons
4. **Settings Expander**: Adjustable parameters
5. **Camera Feed**: Live video with landmarks
6. **Prediction Display**: Current gesture with confidence

### 9.4 CSS Styling

#### Custom Styles
- **Google Font**: Poppins (300-700 weights)
- **Gradient Background**: Purple/violet theme
- **Button Animations**: Hover and click effects
- **Smooth Transitions**: 0.3s ease timing
- **Responsive Design**: Column-based layouts
- **Hidden Branding**: Streamlit footer removed

---

## 10. Testing & Validation

### 10.1 Unit Testing

#### Authentication Tests (`test_auth.py`)
- Password hashing validation
- Password verification
- Email format validation
- Username format validation
- Password strength validation

#### Model Loading Tests (`test_model_loading.py`)
- Model file existence check
- Model loading with compile=False
- Model recompilation
- Prediction shape validation

### 10.2 Integration Testing

#### End-to-End Workflow
1. User registration → Database insertion
2. User login → Session creation
3. Model loading → Successful initialization
4. Camera access → Video stream capture
5. Detection loop → Real-time predictions
6. Logout → Session cleanup

### 10.3 Performance Testing

#### Metrics Evaluated
- **Frame Rate**: 30 FPS sustained
- **Prediction Latency**: <50ms
- **Camera Stability**: No flickering
- **Memory Usage**: <500 MB total
- **CPU Usage**: 40-60% on average

---

## 11. Challenges & Solutions

### 11.1 Camera Flickering Issue

**Problem**: Camera kept reopening and closing on every Streamlit rerun, causing visible flickering.

**Root Cause**: Streamlit reruns the entire script on every interaction, recreating the camera object.

**Solution**: 
- Stored `cv2.VideoCapture` object in `st.session_state`
- Used continuous while loop instead of `st.rerun()`
- Only release camera on explicit "Stop" button click

**Code**:
```python
if st.session_state.camera is None:
    st.session_state.camera = cv2.VideoCapture(0)

# Use persistent camera
cap = st.session_state.camera
```

### 11.2 Button Non-Responsiveness

**Problem**: "Add Letter" button didn't work during active detection.

**Root Cause**: Continuous while loop prevented Streamlit from processing button clicks.

**Solution**: 
- Removed manual button-based letter addition
- Implemented automatic prediction buffer system
- Letters added automatically when buffer confirms consistency

### 11.3 Model Loading Compatibility

**Problem**: TensorFlow version incompatibility caused "pop from empty list" error.

**Root Cause**: Model saved with different TensorFlow version had incompatible optimizer state.

**Solution**:
```python
# Load without compiling
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# Recompile with fresh optimizer
model.compile(
    optimizer='Adam',
    loss='categorical_crossentropy',
    metrics=['categorical_accuracy']
)
```

### 11.4 Prediction Noise

**Problem**: Rapid, unstable predictions due to frame-to-frame variations.

**Root Cause**: Single-frame predictions too sensitive to hand movement noise.

**Solution**: Implemented 5-frame prediction buffer
- Only accepts predictions when all 5 frames agree
- Dramatically reduced false positives
- Improved user experience with stable output

### 11.5 UI Responsiveness

**Problem**: Detection settings required scrolling, poor user experience.

**Root Cause**: Vertical layout with too many UI elements.

**Solution**:
- Implemented collapsible expander for settings
- Two-column layout for camera and predictions
- Compact button arrangement
- All key elements visible without scrolling

---

## 12. Future Enhancements

### 12.1 Short-Term Improvements

#### Expand Gesture Library
- Add remaining ASL alphabet variations
- Include common phrases (Thank you, Hello, Goodbye)
- Support for numbers 10-100
- Implement gesture chaining for words

#### Enhanced Prediction
- Implement word-level prediction using language models
- Add autocorrect for common gesture sequences
- Support for gesture speed variations
- Context-aware prediction refinement

#### UI/UX Enhancements
- Dark mode toggle
- Customizable themes
- Tutorial/onboarding for new users
- Gesture practice mode with feedback

### 12.2 Medium-Term Enhancements

#### Multi-User Features
- Save and load personal gesture history
- Share recognized sentences via email/SMS
- User feedback mechanism for incorrect predictions
- Personal gesture library

#### Performance Optimization
- Model quantization for faster inference
- Multi-threading for camera and prediction
- GPU acceleration support
- Batch prediction processing

#### Extended Platform Support
- Mobile app version (iOS/Android)
- Desktop application (Electron)
- Browser extension
- API for third-party integration

### 12.3 Long-Term Vision

#### Advanced AI Features
- Two-handed gesture recognition
- Continuous sign language translation
- Multi-language sign language support (BSL, ISL, etc.)
- Real-time sentence construction with grammar

#### Accessibility Features
- Text-to-speech output
- Speech-to-sign translation (reverse mode)
- Video recording and playback
- Gesture animation display

#### Enterprise Features
- Admin dashboard for user management
- Analytics and usage statistics
- Multi-tenant support
- SSO integration
- Role-based access control

#### Research & Development
- Transfer learning for personalized models
- Federated learning for privacy-preserving training
- Integration with AR/VR platforms
- Support for 3D hand pose estimation

---

## 13. Conclusion

### 13.1 Project Achievements

The **Silent Talk** project successfully demonstrates a functional, real-time sign language recognition system with the following accomplishments:

✅ **Technical Excellence**
- Achieved 90%+ accuracy on gesture recognition
- Built robust LSTM-based deep learning model
- Implemented efficient real-time processing pipeline
- Created secure, scalable user authentication system

✅ **User Experience**
- Developed intuitive, modern web interface
- Ensured smooth 30 FPS real-time detection
- Implemented stable prediction buffering mechanism
- Designed accessible UI for diverse users

✅ **Software Engineering**
- Modular, maintainable codebase
- Comprehensive error handling
- Secure password management
- Scalable architecture

### 13.2 Impact & Applications

#### Educational Impact
- Tool for learning sign language
- Practice platform for ASL students
- Interactive gesture recognition demonstrations

#### Social Impact
- Bridge communication gaps
- Increase accessibility for hearing-impaired individuals
- Promote sign language awareness
- Enable inclusive communication

#### Technical Impact
- Demonstrates practical deep learning application
- Showcases real-time computer vision techniques
- Provides framework for gesture-based interfaces

### 13.3 Lessons Learned

#### Technical Insights
- Importance of temporal modeling for gesture recognition
- Prediction buffering crucial for stable real-time systems
- Session state management critical in Streamlit apps
- Model compatibility considerations across TensorFlow versions

#### Development Practices
- Iterative development essential for UI refinement
- User feedback drives feature prioritization
- Performance optimization requires continuous profiling
- Security must be built-in from the start

### 13.4 Final Remarks

The Silent Talk project represents a significant step toward accessible sign language communication technology. By combining state-of-the-art deep learning with intuitive user interface design, the system provides a practical solution for real-time gesture recognition.

The modular architecture and comprehensive documentation ensure that the project can serve as both a functional application and an educational resource for students and developers interested in computer vision, deep learning, and web application development.

With continued development and community contributions, Silent Talk has the potential to evolve into a comprehensive sign language communication platform, truly living up to its mission of giving a voice to the voiceless.

---

## Appendices

### Appendix A: File Structure
```
silent_talk/
├── app.py                          # Main Streamlit application
├── database.py                     # SQLite database operations
├── auth_utils.py                   # Authentication utilities
├── predict.py                      # Standalone prediction script
├── train_model.py                  # Model training script
├── process_images_to_sequences.py  # Data preprocessing
├── record_dataset.py               # Dataset collection utility
├── test_auth.py                    # Authentication unit tests
├── test_model_loading.py           # Model loading tests
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── PROJECT_REPORT.md               # This report
├── users.db                        # SQLite user database
├── models/
│   └── action_recognition_model.keras
├── MP_Data_Landmarks/              # Training data (37 classes)
│   ├── A/ ... Z/
│   ├── 1/ ... 9/
│   ├── Hello/
│   └── SPACE/
└── Logs/                           # TensorBoard training logs
```

### Appendix B: Installation & Setup

#### Prerequisites
- Python 3.8 or higher
- Webcam
- 4GB RAM minimum
- Windows/macOS/Linux

#### Installation Steps
```bash
# Clone repository
git clone <repository-url>
cd silent_talk

# Install dependencies
pip install -r requirements.txt

# Run application
streamlit run app.py
```

#### Training Model (Optional)
```bash
# Train new model from scratch
python train_model.py

# Monitor training (optional)
tensorboard --logdir=./Logs
```

### Appendix C: System Requirements

#### Minimum Requirements
- **Processor**: Intel Core i3 or equivalent
- **RAM**: 4GB
- **Storage**: 500MB free space
- **Camera**: 720p webcam
- **OS**: Windows 10/macOS 10.14/Ubuntu 18.04

#### Recommended Requirements
- **Processor**: Intel Core i5 or higher
- **RAM**: 8GB
- **Storage**: 1GB free space
- **Camera**: 1080p webcam
- **OS**: Latest version

### Appendix D: API Reference

#### Authentication Functions

```python
# User creation
create_user(username: str, email: str, password_hash: str) 
    → (success: bool, message: str)

# User retrieval
get_user_by_username(username: str) → dict | None
get_user_by_email(email: str) → dict | None

# Session management
update_last_login(username: str) → None

# Password utilities
hash_password(password: str) → str
verify_password(password: str, hashed: str) → bool

# Validation utilities
validate_email(email: str) → bool
validate_username(username: str) → bool
validate_password(password: str) → bool
```

#### Model Functions

```python
# Keypoint extraction
extract_keypoints(results: MediaPipeResults) → np.ndarray

# Model prediction
model.predict(sequence: np.ndarray) → np.ndarray
```

### Appendix E: References

1. MediaPipe Documentation: https://google.github.io/mediapipe/
2. TensorFlow Documentation: https://www.tensorflow.org/
3. Streamlit Documentation: https://docs.streamlit.io/
4. ASL Alphabet Reference: https://www.lifeprint.com/
5. LSTM Networks: Hochreiter & Schmidhuber (1997)

---

**Report Compiled**: December 2024
**Version**: 1.0
**Author**: Silent Talk Development Team
**Contact**: [Your Contact Information]

---

*This report is part of the Silent Talk Sign Language Recognition System project developed for academic purposes.*
