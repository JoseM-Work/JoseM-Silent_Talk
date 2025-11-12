import streamlit as st
import cv2
import numpy as np
import os
import tensorflow as tf
import mediapipe as mp
import time
import json
import pandas as pd
from collections import deque
from datetime import datetime, timedelta
from database import create_user, get_user_by_username, update_last_login, get_all_users, delete_user, update_username, update_email, update_password
from auth_utils import hash_password, verify_password, validate_email, validate_username, validate_password  # type: ignore

# ---- PAGE CONFIGURATION ----
st.set_page_config(
    page_title="Silent Talk - Sign Language Recognition",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---- CUSTOM CSS STYLING ----
def apply_custom_styles():
    st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Main container background */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        background-attachment: fixed;
    }
    
    /* Welcome banner styling */
    .welcome-banner {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 20px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(0, 0, 0, 0.2);
        animation: fadeInDown 0.8s ease-in-out;
    }
    
    /* Video container */
    .video-container {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.15);
        background: #000;
    }
    
    /* Streamlit button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    .stButton > button:active {
        transform: translateY(0);
    }
    
    /* Form submit button */
    .stFormSubmitButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        width: 100%;
    }
    
    .stFormSubmitButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Text input styling */
    .stTextInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #e0e0e0;
        padding: 0.75rem 1rem;
        font-size: 1rem;
        transition: all 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* Slider styling */
    .stSlider > div > div > div > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Checkbox styling */
    .stCheckbox > label {
        font-weight: 500;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.95);
        border-radius: 10px;
        font-weight: 600;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.95);
    }
    
    [data-testid="stSidebar"] > div:first-child {
        background: rgba(255, 255, 255, 0.95);
    }
    
    /* Force high-contrast text in sidebar (except the gradient user card) */
    [data-testid="stSidebar"] * {
        color: #1f2937 !important; /* near-black for readability */
    }
    .sidebar-user-card * {
        color: #ffffff !important; /* keep white text inside the gradient card */
    }
    
    /* Info, success, error boxes */
    .stAlert {
        border-radius: 10px;
        padding: 1rem;
        font-weight: 500;
    }
    
    /* Success message */
    .stSuccess {
        background: rgba(76, 175, 80, 0.1);
        border-left: 4px solid #4CAF50;
    }
    
    /* Error message */
    .stError {
        background: rgba(244, 67, 54, 0.1);
        border-left: 4px solid #f44336;
    }
    
    /* Info message */
    .stInfo {
        background: rgba(33, 150, 243, 0.1);
        border-left: 4px solid #2196F3;
    }
    
    /* Animation keyframes */
    @keyframes fadeInDown {
        from {
            opacity: 0;
            transform: translateY(-20px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    
    @keyframes fadeIn {
        from {
            opacity: 0;
        }
        to {
            opacity: 1;
        }
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    
    ::-webkit-scrollbar-track {
        background: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    /* Auth hero styling */
    .auth-hero {
        background: linear-gradient(135deg, #4b6cb7 0%, #182848 100%);
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
    }
    .auth-title {
        color: #ffffff;
        font-size: 3rem;
        margin: 0;
        letter-spacing: 0.5px;
    }
    .auth-subtitle {
        color: rgba(255, 255, 255, 0.85);
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    .auth-card {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 2rem;
        box-shadow: 0 6px 24px rgba(0, 0, 0, 0.08);
    }
    </style>
    """, unsafe_allow_html=True)

apply_custom_styles()

# ---- 1. SESSION STATE INITIALIZATION ----
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = None
if 'show_register' not in st.session_state:
    st.session_state.show_register = False
if 'show_admin' not in st.session_state:
    st.session_state.show_admin = False

# Admin usernames (edit this set to grant admin access)
ADMINS = {'admin'}

# ---- 2. SETUP AND MODEL LOADING ----
MODEL_PATH = os.path.join('models', 'action_recognition_model.keras')
DATA_PATH = os.path.join('MP_Data_Landmarks')

# Check if model file exists
if not os.path.exists(MODEL_PATH):
    st.error(f"❌ Error: Model file not found at '{MODEL_PATH}'.")
    st.info("💡 Please make sure you have successfully run the training script and the model is saved.")
    st.markdown("""
    ### How to train the model:
    1. Open a terminal
    2. Run: `python train_model.py`
    3. Wait for training to complete
    4. The model will be saved to the 'models' folder
    """)
    st.stop()

# Check if data path exists
if not os.path.exists(DATA_PATH):
    st.error(f"❌ Error: Data path not found at '{DATA_PATH}'.")
    st.info("💡 Please ensure the landmark data exists.")
    st.stop()

# Load the model with error handling
model = None  # Initialize at module level

if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
    st.session_state.model = None

if not st.session_state.model_loaded:
    try:
        # Load model without compiling (prevents compatibility issues)
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)  # type: ignore
        
        # Recompile the model with Adam optimizer
        model.compile(
            optimizer='Adam',
            loss='categorical_crossentropy',
            metrics=['categorical_accuracy']
        )
        
        st.session_state.model = model
        st.session_state.model_loaded = True
        # Don't show success message here (moved to after login)
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        st.warning("""
        ### Possible solutions:
        1. **Retrain the model**: Run `python train_model.py`
        2. **Check TensorFlow version**: Ensure you have compatible TensorFlow installed
        3. **Delete and retrain**: Delete the model file and train again
        """)
        st.code(f"Error details: {type(e).__name__}: {str(e)}", language="python")
        st.stop()
else:
    model = st.session_state.model

# Load action labels
try:
    actions = np.array(sorted(os.listdir(DATA_PATH)))
    if len(actions) == 0:
        st.error("❌ Error: No action folders found in the data path.")
        st.stop()
except Exception as e:
    st.error(f"❌ Error loading action labels: {e}")
    st.stop()

SEQUENCE_LENGTH = 30

# ---- 3. MEDIAPIPE SETUP ----
mp_holistic = mp.solutions.holistic  # type: ignore
mp_drawing = mp.solutions.drawing_utils  # type: ignore

def extract_keypoints(results):
    lh = np.array([[res.x, res.y, res.z] for res in
                   results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(21 * 3)
    rh = np.array([[res.x, res.y, res.z] for res in
                   results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(21 * 3)
    return np.concatenate([lh, rh])

# ---- 4. AUTHENTICATION FUNCTIONS ----
def login_page():
    """Display the login page."""
    st.markdown("""
    <div class='auth-hero'>
        <h1 class='auth-title'>🤟 Silent Talk</h1>
        <p class='auth-subtitle'>Sign Language Recognition System</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Login form
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div class='auth-card'>
            <h2 style='text-align: center; color: #111827; margin-bottom: 1.5rem;'>🔐 Login</h2>
        </div>
        """, unsafe_allow_html=True)
        
        with st.form("login_form"):
            username = st.text_input("👤 Username", placeholder="Enter your username")
            password = st.text_input("🔑 Password", type="password", placeholder="Enter your password")
            submit = st.form_submit_button("🚀 Login", use_container_width=True)
            
            if submit:
                if not username or not password:
                    st.error("❌ Please fill in all fields")
                else:
                    user = get_user_by_username(username)
                    if user and verify_password(password, user['password_hash']):
                        st.session_state.logged_in = True
                        st.session_state.username = username
                        update_last_login(username)
                        st.success(f"✅ Welcome back, {username}!")
                        st.session_state.show_admin = True if username in ADMINS else False
                        st.rerun()
                    else:
                        st.error("❌ Invalid username or password")
        
        st.markdown("<div style='text-align: center; margin-top: 1.5rem;'>", unsafe_allow_html=True)
        if st.button("📝 Don't have an account? Register here", use_container_width=True):
            st.session_state.show_register = True
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

def register_page():
    """Display the registration page."""
    st.markdown("""
    <div class='auth-hero'>
        <h1 class='auth-title'>🤟 Silent Talk</h1>
        <p class='auth-subtitle'>Sign Language Recognition System</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Registration form
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div class='auth-card'>
            <h2 style='text-align: center; color: #111827; margin-bottom: 1.5rem;'>📝 Register</h2>
        </div>
        """, unsafe_allow_html=True)
        
        with st.form("register_form"):
            username = st.text_input("👤 Username", placeholder="Choose a username (3-20 chars, alphanumeric)")
            email = st.text_input("📧 Email", placeholder="Enter your email")
            password = st.text_input("🔑 Password", type="password", placeholder="Choose a password (min 6 chars)")
            confirm_password = st.text_input("🔑 Confirm Password", type="password", placeholder="Re-enter your password")
            submit = st.form_submit_button("🚀 Create Account", use_container_width=True)
            
            if submit:
                # Validation
                errors = []
                if not username or not email or not password or not confirm_password:
                    errors.append("All fields are required")
                if not validate_username(username):
                    errors.append("Username must be alphanumeric and at least 3 characters")
                if not validate_email(email):
                    errors.append("Invalid email format")
                if not validate_password(password):
                    errors.append("Password must be at least 6 characters")
                if password != confirm_password:
                    errors.append("Passwords do not match")
                
                if errors:
                    for error in errors:
                        st.error(f"❌ {error}")
                else:
                    # Create user
                    password_hash = hash_password(password)
                    success, message = create_user(username, email, password_hash)
                    if success:
                        st.success(f"✅ {message} You can now log in.")
                        st.session_state.show_register = False
                        st.rerun()
                    else:
                        st.error(f"❌ {message}")
        
        st.markdown("<div style='text-align: center; margin-top: 1.5rem;'>", unsafe_allow_html=True)
        if st.button("🔙 Already have an account? Login here", use_container_width=True):
            st.session_state.show_register = False
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

# ---- 5. STREAMLIT APPLICATION ----
if not st.session_state.logged_in:
    if st.session_state.show_register:
        register_page()
    else:
        login_page()
    st.stop()

# Logged-in content
st.markdown(f"""
<div class='welcome-banner'>
    <h1 style='color: white; margin: 0; font-size: 2.5rem;'>🤟 Silent Talk</h1>
    <p style='font-size: 1.3rem; margin: 0.5rem 0;'>Welcome back, {st.session_state.username}! 👋</p>
    <p style='font-size: 0.9rem; opacity: 0.9; margin: 0;'>Powered by MediaPipe & TensorFlow</p>
</div>
""", unsafe_allow_html=True)

# Sidebar with user info and logout
with st.sidebar:
    st.markdown(f"""
    <div class='sidebar-user-card' style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                padding: 1.5rem; border-radius: 12px; margin-bottom: 1.5rem; text-align: center;'>
        <h3 style='color: white; margin: 0;'>👤 {st.session_state.username}</h3>
        <p style='color: rgba(255,255,255,0.8); font-size: 0.9rem; margin: 0.5rem 0 0 0;'>Logged In</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Model status indicator
    st.success("✅ Model loaded successfully!")
    
    st.markdown("### 📊 Quick Info")
    st.info("💡 **Tip:** Ensure good lighting and clear hand visibility for better detection accuracy.")
    
    st.markdown("### ℹ️ About")
    st.markdown("""
    **Silent Talk** uses:
    - MediaPipe for hand tracking
    - LSTM neural network for gesture recognition
    - Real-time webcam processing
    """)

    if st.session_state.username in ADMINS:
        st.markdown("---")
        st.markdown("### 👑 Admin Panel")
        
        # Initialize admin mode state
        if 'admin_mode' not in st.session_state:
            st.session_state.admin_mode = 'users'  # Default to users management
        
        # Admin navigation
        admin_mode = st.radio(
            "Select Admin Function:",
            ["👥 Manage Users", "📊 Analytics"],
            index=0 if st.session_state.admin_mode == 'users' else 1,
            key="admin_nav"
        )
        
        # Update admin mode based on selection
        if "Manage Users" in admin_mode:
            st.session_state.admin_mode = 'users'
        elif "Analytics" in admin_mode:
            st.session_state.admin_mode = 'analytics'
        
        st.session_state.show_admin = True
        
        st.markdown("---")
        # Dataset Recording Link
        st.markdown("### 🎥 Dataset Recording")
        st.info("📌 Add new signs to the dataset")
        
        # Instructions and link
        st.markdown("""
        To record new sign language gestures:
        1. Open a **new terminal** window
        2. Run: `streamlit run record_dataset.py`
        3. Follow the on-screen instructions
        """)
        
        # Quick launch button (Windows)
        if st.button("🚀 Open Dataset Recorder", use_container_width=True, type="primary"):
            import subprocess
            try:
                # Launch in new window
                subprocess.Popen(
                    ['streamlit', 'run', 'record_dataset.py'],
                    creationflags=subprocess.CREATE_NEW_CONSOLE if os.name == 'nt' else 0
                )
                st.success("✅ Dataset recorder launched in new window!")
            except Exception as e:
                st.error(f"❌ Error launching recorder: {e}")
                st.info("Please manually run: `streamlit run record_dataset.py`")

    st.markdown("---")
    if st.button("🚪 Logout", use_container_width=True, type="primary"):
        st.session_state.logged_in = False
        st.session_state.username = None
        st.session_state.show_admin = False
        st.rerun()

# Admin panel
if st.session_state.show_admin and st.session_state.username in ADMINS:
    # Determine which admin section to show based on sidebar selection
    if st.session_state.admin_mode == 'users':
        # ========== USER MANAGEMENT SECTION ==========
        st.markdown("### 👥 Admin: Users Management")
        search = st.text_input("Search users by username or email")
        users = get_all_users()
        if search:
            s = search.lower()
            users = [u for u in users if s in u['username'].lower() or s in u['email'].lower()]

        # Render users table
        for u in users:
            with st.expander(f"🧑 {u['username']} — {u['email']}"):
                col_a, col_b, col_c, col_d = st.columns([1,1,1,1])
                with col_a:
                    new_username = st.text_input(f"New username (ID {u['id']})", value=u['username'], key=f"uname_{u['id']}")
                    if st.button("Save Username", key=f"save_un_{u['id']}"):
                        ok, msg = update_username(u['id'], new_username)
                        st.success(msg) if ok else st.error(msg)
                with col_b:
                    new_email = st.text_input(f"New email (ID {u['id']})", value=u['email'], key=f"email_{u['id']}")
                    if st.button("Save Email", key=f"save_em_{u['id']}"):
                        ok, msg = update_email(u['id'], new_email)
                        st.success(msg) if ok else st.error(msg)
                with col_c:
                    new_pwd = st.text_input("Reset password", type="password", key=f"pwd_{u['id']}")
                    if st.button("Save Password", key=f"save_pw_{u['id']}"):
                        if len(new_pwd) < 6:
                            st.error("Password must be at least 6 characters")
                        else:
                            from auth_utils import hash_password
                            ok, msg = update_password(u['id'], hash_password(new_pwd))
                            st.success(msg) if ok else st.error(msg)
                with col_d:
                    if st.button("Delete User", key=f"del_{u['id']}"):
                        ok, msg = delete_user(u['id'])
                        st.success(msg) if ok else st.error(msg)
    
    elif st.session_state.admin_mode == 'analytics':
        # ========== ANALYTICS SECTION ==========
        users = get_all_users()  # Load users for analytics
        st.markdown("---")
        
        # =========================
        # 📊 ANALYTICS & VISUALIZATIONS
        # =========================
        st.markdown("### 📊 Analytics Dashboard")
        
        # Helper function to parse timestamps
        def parse_ts(ts):
            try:
                if not ts:
                    return None
                return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
            except:
                return None
        
        # --- USER ANALYTICS ---
        with st.expander("👥 User Analytics", expanded=True):
            total_users = len(users)
            total_users = len(users)
            now = datetime.now()
            last_7 = now - timedelta(days=7)
            
            new_last_7 = 0
            active_last_7 = 0
            never_logged_in = 0
            
            # Prepare daily counts for the last 30 days
            today = now.date()
            date_range = [(today - timedelta(days=i)) for i in range(29, -1, -1)]
            created_counts = {d.isoformat(): 0 for d in date_range}
            
            for u in users:
                ca = parse_ts(u.get("created_at"))
                ll = parse_ts(u.get("last_login"))
                if ca and ca >= last_7:
                    new_last_7 += 1
                if ll and ll >= last_7:
                    active_last_7 += 1
                if not ll:
                    never_logged_in += 1
                if ca:
                    key = ca.date().isoformat()
                    if key in created_counts:
                        created_counts[key] += 1
            
            # Summary metrics
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("👥 Total Users", total_users)
            c2.metric("🆕 New (7 days)", new_last_7)
            c3.metric("✅ Active (7 days)", active_last_7)
            c4.metric("❌ Never Logged In", never_logged_in)
            
            # User growth chart (last 30 days)
            st.markdown("#### 📈 User Growth (Last 30 Days)")
            growth_df = pd.DataFrame({
                'Date': list(created_counts.keys()),
                'New Users': list(created_counts.values())
            })
            st.bar_chart(growth_df.set_index('Date'))
            
            # User engagement pie chart
            st.markdown("#### 🥧 User Engagement")
            if total_users > 0:
                engagement_data = pd.DataFrame({
                    'Status': ['Active (Logged In)', 'Never Logged In'],
                    'Count': [total_users - never_logged_in, never_logged_in]
                })
                # Create two columns for metrics and pie chart
                col_e1, col_e2 = st.columns([1, 1])
                with col_e1:
                    st.metric("✅ Active Users", total_users - never_logged_in, 
                             f"{((total_users - never_logged_in)/total_users*100):.1f}%")
                    st.metric("❌ Inactive Users", never_logged_in,
                             f"{(never_logged_in/total_users*100):.1f}%")
                with col_e2:
                    # Create pie chart data (Streamlit doesn't have native pie, use pyplot)
                    import matplotlib.pyplot as plt
                    fig, ax = plt.subplots(figsize=(5, 5))
                    colors = ['#4CAF50', '#f44336']
                    explode = (0.05, 0)
                    ax.pie(engagement_data['Count'], labels=engagement_data['Status'], 
                           autopct='%1.1f%%', startangle=90, colors=colors, explode=explode)
                    ax.axis('equal')
                    plt.title('User Engagement Distribution')
                    st.pyplot(fig)
        
        # --- MODEL PERFORMANCE ANALYTICS ---
        with st.expander("🤖 Model Performance Analytics", expanded=True):
            metrics_path = os.path.join("performance_metrics", "metrics.json")
            
            if os.path.exists(metrics_path):
                try:
                    with open(metrics_path, "r", encoding="utf-8") as f:
                        m = json.load(f)
                    
                    overall = m.get("overall_metrics", {})
                    n_classes = m.get("num_classes", None)
                    test_samples = m.get("test_samples", None)
                    per_class = m.get("per_class_metrics", {})
                    confused_pairs = m.get("confused_pairs", [])
                    
                    # Overall metrics
                    st.markdown("#### 📊 Overall Model Metrics")
                    cc1, cc2, cc3, cc4 = st.columns(4)
                    cc1.metric("🎯 Accuracy", f"{overall.get('accuracy', 0.0)*100:.2f}%")
                    cc2.metric("📈 F1 (Weighted)", f"{overall.get('f1_weighted', 0.0)*100:.2f}%")
                    cc3.metric("📉 F1 (Macro)", f"{overall.get('f1_macro', 0.0)*100:.2f}%")
                    cc4.metric("🌟 Micro AUC", f"{overall.get('micro_auc', 0.0):.3f}")
                    
                    st.caption(f"📋 Classes: {n_classes} | Test Samples: {test_samples}")
                    st.markdown("---")
                    
                    # Sign performance analysis
                    st.markdown("#### 🔤 Sign Performance Analysis")
                    
                    # Build performance categories
                    perfect_signs = []
                    moderate_signs = []
                    weak_signs = []
                    
                    for label, vals in per_class.items():
                        f1 = float(vals.get("f1_score", 0.0))
                        if f1 >= 0.95:
                            perfect_signs.append((label, f1, int(vals.get("support", 0))))
                        elif f1 >= 0.65:
                            moderate_signs.append((label, f1, int(vals.get("support", 0))))
                        else:
                            weak_signs.append((label, f1, int(vals.get("support", 0))))
                    
                    # Display categories
                    tab1, tab2, tab3 = st.tabs(["✅ Perfect Signs", "⚠️ Moderate Signs", "❌ Weak Signs"])
                    
                    with tab1:
                        st.success(f"**{len(perfect_signs)} signs** with excellent performance (F1 ≥ 0.95)")
                        if perfect_signs:
                            perfect_signs.sort(key=lambda x: x[1], reverse=True)
                            st.write("**Why**: Distinct hand shapes/poses, clearer landmark separation, better data coverage")
                            # Convert to DataFrame for visualization
                            perfect_df = pd.DataFrame(perfect_signs, columns=['Sign', 'F1-Score', 'Support'])
                            # Bar chart for F1 scores
                            st.bar_chart(perfect_df.set_index('Sign')['F1-Score'])
                            # Show compact table below
                            with st.expander("📋 View detailed data"):
                                st.dataframe(perfect_df, use_container_width=True, hide_index=True)
                    
                    with tab2:
                        st.warning(f"**{len(moderate_signs)} signs** with moderate performance (0.65 ≤ F1 < 0.95)")
                        if moderate_signs:
                            moderate_signs.sort(key=lambda x: x[1], reverse=True)
                            st.write("**Why**: Visual overlap, orientation sensitivity, intermittent landmark coverage")
                            # Convert to DataFrame for visualization
                            moderate_df = pd.DataFrame(moderate_signs, columns=['Sign', 'F1-Score', 'Support'])
                            # Bar chart for F1 scores
                            st.bar_chart(moderate_df.set_index('Sign')['F1-Score'])
                            # Show compact table below
                            with st.expander("📋 View detailed data"):
                                st.dataframe(moderate_df, use_container_width=True, hide_index=True)
                    
                    with tab3:
                        st.error(f"**{len(weak_signs)} signs** with weak/poor performance (F1 < 0.65)")
                        if weak_signs:
                            weak_signs.sort(key=lambda x: x[1])
                            st.write("**Why**: Underrepresented data, ambiguous gestures, static poses lacking motion cues")
                            # Convert to DataFrame for visualization
                            weak_df = pd.DataFrame(weak_signs, columns=['Sign', 'F1-Score', 'Support'])
                            # Bar chart for F1 scores (sorted ascending to show worst first)
                            st.bar_chart(weak_df.set_index('Sign')['F1-Score'])
                            # Show compact table below
                            with st.expander("📋 View detailed data"):
                                st.dataframe(weak_df, use_container_width=True, hide_index=True)
                            
                            # Recommendations
                            st.markdown("**🎯 Recommendations:**")
                            st.info("""\n                        1. Collect **more samples** for signs with F1 = 0.00\n                        2. Apply **data augmentation** (rotation, scale, translation)\n                        3. Review **gesture guidelines** for commonly confused pairs\n                        4. Consider **class weighting** or focal loss for minority classes\n                        """)
                    
                    st.markdown("---")
                    
                    # Sign performance distribution donut chart
                    st.markdown("#### 🍩 Sign Performance Distribution")
                    perf_categories = {
                        'Perfect (F1≥0.95)': len(perfect_signs),
                        'Moderate (0.65≤F1<0.95)': len(moderate_signs),
                        'Weak (F1<0.65)': len(weak_signs)
                    }
                    
                    col_p1, col_p2 = st.columns([1, 1])
                    with col_p1:
                        # Display category counts
                        st.metric("✅ Perfect Signs", len(perfect_signs), 
                                 f"{len(perfect_signs)/len(per_class)*100:.1f}%")
                        st.metric("⚠️ Moderate Signs", len(moderate_signs),
                                 f"{len(moderate_signs)/len(per_class)*100:.1f}%")
                        st.metric("❌ Weak Signs", len(weak_signs),
                                 f"{len(weak_signs)/len(per_class)*100:.1f}%")
                    
                    with col_p2:
                        # Donut chart for performance distribution
                        import matplotlib.pyplot as plt
                        fig, ax = plt.subplots(figsize=(5, 5))
                        colors = ['#4CAF50', '#FFC107', '#f44336']
                        wedges, texts, autotexts = ax.pie(
                            list(perf_categories.values()),
                            labels=list(perf_categories.keys()),
                            autopct='%1.1f%%',
                            startangle=90,
                            colors=colors,
                            wedgeprops=dict(width=0.5)  # Creates donut effect
                        )
                        for autotext in autotexts:
                            autotext.set_color('white')
                            autotext.set_fontweight('bold')
                        ax.axis('equal')
                        plt.title('Sign Performance Categories')
                        st.pyplot(fig)
                    
                    st.markdown("---")
                    
                    # F1-Score distribution chart
                    st.markdown("#### 📈 F1-Score Distribution (All Signs)")
                    all_signs_data = [(label, float(vals.get("f1_score", 0.0))) 
                                     for label, vals in per_class.items()]
                    all_signs_data.sort(key=lambda x: x[1], reverse=True)
                    
                    f1_df = pd.DataFrame(all_signs_data, columns=['Sign', 'F1-Score'])
                    st.bar_chart(f1_df.set_index('Sign'))
                    
                    # Add line chart overlay showing trend
                    st.caption("📊 Trend line: Shows performance gradient from best to worst")
                    st.line_chart(f1_df.set_index('Sign'))
                    
                    st.markdown("---")
                    
                    # Confusion pairs
                    st.markdown("#### 🔀 Common Confusion Pairs")
                    if confused_pairs:
                        st.warning(f"Found **{len(confused_pairs)}** significant confusion patterns")
                        # Create visualization for confusion pairs
                        confusion_data = []
                        for pair in confused_pairs[:10]:  # Top 10
                            confusion_data.append({
                                'Pair': f"{pair['true_label']} → {pair['predicted_label']}",
                                'Confusion Rate': pair['confusion_rate'] * 100
                            })
                        
                        confusion_viz_df = pd.DataFrame(confusion_data)
                        st.bar_chart(confusion_viz_df.set_index('Pair'))
                        
                        # Show detailed table in expander
                        with st.expander("📋 View confusion details"):
                            confusion_df = pd.DataFrame(confused_pairs[:10])
                            confusion_df.columns = ['True Sign', 'Predicted As', 'Confusion Rate']
                            confusion_df['Confusion Rate'] = confusion_df['Confusion Rate'].apply(lambda x: f"{x*100:.1f}%")
                            st.dataframe(confusion_df, use_container_width=True, hide_index=True)
                        
                        st.markdown("**💡 Common Issues:**")
                        st.info("""\n                    • **Visual similarity**: C↔O, R↔H, W↔7 (hand shapes overlap)\n                    • **Orientation sensitivity**: Small rotations change landmark geometry\n                    • **Static gestures**: SPACE, digits lack temporal distinction\n                    • **Recording variance**: Lighting, camera angle, occlusions\n                    """)
                    else:
                        st.success("No significant confusion patterns detected!")
                    
                    st.markdown("---")
                    
                    # Performance dashboard image
                    st.markdown("#### 📈 Performance Dashboard")
                    dashboard_img = os.path.join("performance_metrics", "performance_dashboard.png")
                    if os.path.exists(dashboard_img):
                        st.image(dashboard_img, caption="Comprehensive Performance Dashboard", use_container_width=True)
                    else:
                        st.info("Dashboard image not found. Run `python evaluate_model.py` to generate.")
                
                except Exception as e:
                    st.error(f"Error loading metrics: {e}")
                    st.info("Run `python evaluate_model.py` to generate performance metrics.")
            else:
                st.info("📝 No performance metrics found. Run `python evaluate_model.py` to generate comprehensive analytics.")
    
    st.markdown("---")

# Top section: Controls and Settings in one row
if st.session_state.username in ADMINS:
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()
col_header1, col_header2 = st.columns([2, 1])

with col_header1:
    st.markdown("### 🎥 Live Sign Language Detection")
    
with col_header2:
    # Control buttons in compact layout
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        start_detection = st.button("🚀 Start", use_container_width=True, type="primary")
    with col_btn2:
        stop_detection = st.button("🛑 Stop", use_container_width=True)

# Compact detection settings
with st.expander("⚙️ Settings", expanded=False):
    col_set1, col_set2, col_set3 = st.columns(3)
    with col_set1:
        confidence_threshold = st.slider("Confidence", 0.1, 1.0, 0.5, 0.05)
    with col_set2:
        detection_sensitivity = st.slider("Sensitivity", 0.1, 1.0, 0.5, 0.1)
    with col_set3:
        show_landmarks = st.checkbox("Show Landmarks", value=True)

st.markdown("<div style='margin: 0.5rem 0;'></div>", unsafe_allow_html=True)

# Main layout: Video, Prediction, and Sentence in one row
col1, col2 = st.columns([2, 1])

with col1:
    # Video feed
    st.markdown("""<div style='background: #f8f9fa; padding: 0.5rem; border-radius: 8px; 
                text-align: center; margin-bottom: 0.5rem;'>
        <h4 style='color: #667eea; margin: 0; font-size: 1rem;'>📹 Camera Feed</h4>
    </div>""", unsafe_allow_html=True)
    video_placeholder = st.empty()
    
with col2:
    # Current prediction display
    st.markdown("""<div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                padding: 0.5rem; border-radius: 8px; text-align: center; margin-bottom: 0.5rem;'>
        <h4 style='color: white; margin: 0; font-size: 1rem;'>📝 Current Prediction</h4>
    </div>""", unsafe_allow_html=True)
    prediction_placeholder = st.empty()

# Initialize detection state
if 'detection_active' not in st.session_state:
    st.session_state.detection_active = False
if 'current_predicted_letter' not in st.session_state:
    st.session_state.current_predicted_letter = None
if 'current_confidence' not in st.session_state:
    st.session_state.current_confidence = 0.0
if 'sequence' not in st.session_state:
    st.session_state.sequence = []
if 'stable_prediction' not in st.session_state:
    st.session_state.stable_prediction = None
if 'stable_count' not in st.session_state:
    st.session_state.stable_count = 0
if 'camera' not in st.session_state:
    st.session_state.camera = None
if 'prediction_buffer' not in st.session_state:
    st.session_state.prediction_buffer = deque(maxlen=5)  # Buffer for last 5 predictions

if start_detection:
    st.session_state.detection_active = True
    st.session_state.sequence = []  # Reset sequence when starting
    st.session_state.stable_prediction = None
    st.session_state.stable_count = 0
    st.session_state.prediction_buffer.clear()
    # Open camera if not already open
    if st.session_state.camera is None:
        st.session_state.camera = cv2.VideoCapture(0)
    
if stop_detection:
    st.session_state.detection_active = False
    st.session_state.sequence = []
    st.session_state.stable_prediction = None
    st.session_state.stable_count = 0
    st.session_state.prediction_buffer.clear()
    # Release camera when stopping
    if st.session_state.camera is not None:
        st.session_state.camera.release()
        st.session_state.camera = None
        cv2.destroyAllWindows()

# ---- 6. DETECTION LOOP ----
if st.session_state.detection_active:
    # Use persistent camera from session state
    cap = st.session_state.camera
    
    if cap is None or not cap.isOpened():
        st.error("❌ Error: Could not open webcam. Please check your camera permissions.")
        st.session_state.detection_active = False
        st.session_state.camera = None
        st.stop()

    # Use session state for persistent variables
    sequence = st.session_state.sequence
    threshold = confidence_threshold
    prediction_buffer = st.session_state.prediction_buffer
    
    # Initialize variables
    current_prediction = None
    current_confidence = 0.0
    
    with mp_holistic.Holistic(min_detection_confidence=detection_sensitivity,
                              min_tracking_confidence=detection_sensitivity) as holistic:

        # Continuous loop - only breaks when user clicks stop
        while st.session_state.detection_active:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue
                
            # Process frame
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            # Draw landmarks if enabled
            if show_landmarks:
                mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                        mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=2),
                                        mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=1))
                mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
                                        mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                                        mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=1))

            # Extract keypoints and make prediction
            keypoints = extract_keypoints(results)
            sequence.append(keypoints)
            sequence = sequence[-SEQUENCE_LENGTH:]

            if len(sequence) == SEQUENCE_LENGTH:
                try:
                    res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                    if len(res) > 0 and len(actions) > 0:
                        predicted_action = actions[np.argmax(res)]
                        current_confidence = res[np.argmax(res)]
                        
                        # Always show top prediction for debugging
                        current_prediction = predicted_action
                        
                        if current_confidence > threshold:
                            prediction_buffer.append(predicted_action)
                            
                            # Clear buffer when it's full (without adding to sentence)
                            if len(prediction_buffer) == prediction_buffer.maxlen:
                                if all(x == predicted_action for x in prediction_buffer):
                                    prediction_buffer.clear()  # reset after confirming
                                    st.session_state.prediction_buffer = prediction_buffer
                except Exception as e:
                    # Show error for debugging
                    current_prediction = f"Error: {str(e)[:50]}"
                    current_confidence = 0.0

            # Update session state
            st.session_state.sequence = sequence
            st.session_state.prediction_buffer = prediction_buffer

            # Update video feed
            video_placeholder.image(image, channels="BGR", use_container_width=True)

            # Update prediction display
            if current_prediction:
                prediction_html = f"""
                <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                            color: white;
                            padding: 1.25rem;
                            border-radius: 10px;
                            text-align: center;'>
                    <h1 style='margin:0; font-size: 2.5rem;'>{current_prediction}</h1>
                    <p style='margin:0.5rem 0 0 0; font-size: 0.8rem; opacity: 0.9;'>{current_confidence*100:.1f}%</p>
                </div>
                """
                prediction_placeholder.markdown(prediction_html, unsafe_allow_html=True)
            else:
                prediction_placeholder.markdown("""
                <div style='background: #f8f9fa;
                            color: #999;
                            padding: 1.25rem;
                            border-radius: 10px;
                            text-align: center;
                            border: 2px dashed #ccc;'>
                    <p style='margin:0; font-size: 0.9rem;'>Detecting...</p>
                </div>
                """, unsafe_allow_html=True)
            
            # Small delay to control frame rate
            time.sleep(0.03)
else:
    # Show placeholder when detection is not active
    video_placeholder.markdown("""
    <div style='background: linear-gradient(135deg, #667eea20 0%, #764ba220 100%);
                padding: 3rem 1rem;
                border-radius: 10px;
                text-align: center;
                border: 3px dashed #667eea;'>
        <h3 style='color: #667eea; margin: 0 0 0.5rem 0; font-size: 1.2rem;'>🎥 Camera Ready</h3>
        <p style='color: #666; margin: 0; font-size: 0.85rem;'>Click "Start" to begin</p>
    </div>
    """, unsafe_allow_html=True)
    
    prediction_placeholder.markdown("""
    <div style='background: #f8f9fa;
                padding: 1.25rem;
                border-radius: 10px;
                text-align: center;
                border: 2px dashed #ccc;'>
        <p style='margin:0; font-size: 0.9rem; color: #999;'>Waiting...</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)
