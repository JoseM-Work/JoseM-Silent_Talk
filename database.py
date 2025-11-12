import sqlite3
import os
from datetime import datetime

# Database file path
DB_PATH = os.path.join('users.db')


def init_db():
    """Initialize the database and create the users table if it doesn't exist."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_login TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()


def create_user(username, email, password_hash):
    """
    Create a new user in the database.
    
    Args:
        username (str): The username
        email (str): The user's email
        password_hash (str): The hashed password
    
    Returns:
        tuple: (success: bool, message: str)
    """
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
        if 'username' in str(e):
            return False, "Username already exists!"
        elif 'email' in str(e):
            return False, "Email already exists!"
        else:
            return False, "User creation failed!"
    except Exception as e:
        return False, f"Error: {str(e)}"


def get_user_by_username(username):
    """
    Retrieve a user by username.
    
    Args:
        username (str): The username to search for
    
    Returns:
        dict or None: User data if found, None otherwise
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT id, username, email, password_hash, created_at, last_login
        FROM users
        WHERE username = ?
    ''', (username,))
    
    row = cursor.fetchone()
    conn.close()
    
    if row:
        return {
            'id': row[0],
            'username': row[1],
            'email': row[2],
            'password_hash': row[3],
            'created_at': row[4],
            'last_login': row[5]
        }
    return None


def get_user_by_email(email):
    """
    Retrieve a user by email.
    
    Args:
        email (str): The email to search for
    
    Returns:
        dict or None: User data if found, None otherwise
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        SELECT id, username, email, password_hash, created_at, last_login
        FROM users
        WHERE email = ?
    ''', (email,))
    
    row = cursor.fetchone()
    conn.close()
    
    if row:
        return {
            'id': row[0],
            'username': row[1],
            'email': row[2],
            'password_hash': row[3],
            'created_at': row[4],
            'last_login': row[5]
        }
    return None


def update_last_login(username):
    """
    Update the last login timestamp for a user.
    
    Args:
        username (str): The username
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    cursor.execute('''
        UPDATE users
        SET last_login = CURRENT_TIMESTAMP
        WHERE username = ?
    ''', (username,))
    
    conn.commit()
    conn.close()


# Initialize the database when this module is imported
init_db()

def get_all_users():
    """
    Retrieve all users sorted by creation time (newest first).
    Returns:
        list[dict]: [{id, username, email, created_at, last_login}, ...]
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT id, username, email, created_at, last_login
        FROM users
        ORDER BY created_at DESC
    ''')
    rows = cursor.fetchall()
    conn.close()
    return [
        {
            'id': row[0],
            'username': row[1],
            'email': row[2],
            'created_at': row[3],
            'last_login': row[4],
        }
        for row in rows
    ]

def delete_user(user_id):
    """
    Delete a user by ID.
    Returns: (success: bool, message: str)
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('DELETE FROM users WHERE id = ?', (user_id,))
        conn.commit()
        conn.close()
        return True, 'User deleted successfully'
    except Exception as e:
        return False, f'Error: {str(e)}'

def update_username(user_id, new_username):
    """
    Update username for a user.
    Returns: (success: bool, message: str)
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('UPDATE users SET username = ? WHERE id = ?', (new_username, user_id))
        conn.commit()
        conn.close()
        return True, 'Username updated successfully'
    except sqlite3.IntegrityError:
        return False, 'Username already exists'
    except Exception as e:
        return False, f'Error: {str(e)}'

def update_email(user_id, new_email):
    """
    Update email for a user.
    Returns: (success: bool, message: str)
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('UPDATE users SET email = ? WHERE id = ?', (new_email, user_id))
        conn.commit()
        conn.close()
        return True, 'Email updated successfully'
    except sqlite3.IntegrityError:
        return False, 'Email already exists'
    except Exception as e:
        return False, f'Error: {str(e)}'

def update_password(user_id, new_password_hash):
    """
    Update password hash for a user.
    Returns: (success: bool, message: str)
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute('UPDATE users SET password_hash = ? WHERE id = ?', (new_password_hash, user_id))
        conn.commit()
        conn.close()
        return True, 'Password updated successfully'
    except Exception as e:
        return False, f'Error: {str(e)}'

