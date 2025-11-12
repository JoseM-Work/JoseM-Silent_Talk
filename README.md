# Silent Talk - Sign Language Detection with Authentication

A real-time sign language recognition system powered by MediaPipe and TensorFlow, now featuring user authentication.

## Features

### 🔐 Authentication System
- **User Registration**: Create a new account with username, email, and password
- **Secure Login**: Password hashing using SHA-256
- **Session Management**: Persistent login sessions using Streamlit session state
- **User Validation**: 
  - Username: 3-20 characters, alphanumeric and underscores only
  - Email: Valid email format validation
  - Password: Minimum 6 characters

### 🤖 Sign Language Recognition
- Real-time hand gesture detection using MediaPipe
- LSTM-based neural network for action recognition
- Supports A-Z and 0-9 sign language gestures
- Live webcam feed with prediction overlay

## Installation

1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Application

```bash
streamlit run app.py
```

### First Time Setup

1. **Register an Account**:
   - Click "Register Here" on the login page
   - Fill in your username, email, and password
   - Click "Register"

2. **Login**:
   - Enter your username and password
   - Click "Login"

3. **Use Sign Language Detection**:
   - Once logged in, click "Start Webcam"
   - Perform sign language gestures
   - See real-time predictions on screen

### Training the Model (Optional)

If you want to train your own model:

```bash
python train_model.py
```

## Project Structure

```
silent_talk/
├── app.py                          # Main Streamlit application with auth
├── database.py                     # SQLite database operations
├── auth_utils.py                   # Authentication utilities
├── predict.py                      # Standalone prediction script
├── train_model.py                  # Model training script
├── process_images_to_sequences.py  # Data preprocessing
├── create_diagram.py               # Diagram generation
├── requirements.txt                # Python dependencies
├── users.db                        # SQLite database (auto-created)
├── models/                         # Trained models directory
└── MP_Data_Images/                 # Training data directory
```

## Database Schema

The application uses SQLite for user management:

**users table**:
- `id`: Primary key (auto-increment)
- `username`: Unique username
- `email`: Unique email address
- `password_hash`: SHA-256 hashed password
- `created_at`: Account creation timestamp
- `last_login`: Last login timestamp

## Security Features

- Passwords are hashed using SHA-256 before storage
- SQL injection prevention through parameterized queries
- Session-based authentication
- Input validation for all user inputs

## Technologies Used

- **Streamlit**: Web application framework
- **TensorFlow/Keras**: Deep learning model
- **MediaPipe**: Hand landmark detection
- **OpenCV**: Image processing
- **SQLite**: User database
- **NumPy**: Numerical operations

## Notes

- The webcam feature requires camera permissions
- The model file must be present in `models/action_recognition_model.keras`
- Training data should be in `MP_Data_Images/` directory
- Database file `users.db` is automatically created on first run

## Logout

To logout, click the "Logout" button in the sidebar.

## Support

For issues or questions, please refer to the project documentation or contact the development team.
