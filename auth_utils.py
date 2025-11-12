import re
import hashlib

def hash_password(password):
    """Hash a password using SHA256."""
    return hashlib.sha256(password.encode()).hexdigest()

def verify_password(password, hashed):
    """Verify a password against its hash."""
    return hash_password(password) == hashed

def validate_email(email):
    """Check if email format is valid."""
    return re.match(r"[^@]+@[^@]+\.[^@]+", email)

def validate_username(username):
    """Ensure username is alphanumeric and at least 3 chars."""
    return len(username) >= 3 and username.isalnum()

def validate_password(password):
    """Ensure password has at least 6 chars."""
    return len(password) >= 6
