"""
Database module for RAG AI Agent
Handles SQLite3 operations for authentication, sessions, messages, and files
"""

import sqlite3
import os
from datetime import datetime
from typing import Optional, List, Dict, Any
import bcrypt


class Database:
    """SQLite3 database handler for the RAG AI Agent"""
    
    def __init__(self, db_path: str = "rag_agent.db"):
        """Initialize database connection and create tables"""
        self.db_path = db_path
        self.init_db()
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def init_db(self):
        """Create all database tables"""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        # Users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                api_key TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Sessions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                humanize_mode BOOLEAN DEFAULT 0,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        ''')
        
        # Messages table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                sentiment TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            )
        ''')
        
        # Files table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                session_id INTEGER,
                filename TEXT NOT NULL,
                filepath TEXT NOT NULL,
                filetype TEXT NOT NULL,
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            )
        ''')
        
        # API Keys table (for storing user API keys securely)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS api_keys (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL UNIQUE,
                encrypted_key TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        ''')
        
        conn.commit()
        conn.close()
    
    # ==================== USER OPERATIONS ====================
    
    def create_user(self, username: str, password: str) -> Optional[int]:
        """Create a new user with hashed password"""
        try:
            password_hash = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, password_hash.decode('utf-8'))
            )
            user_id = cursor.lastrowid
            conn.commit()
            conn.close()
            return user_id
        except sqlite3.IntegrityError:
            return None
    
    def verify_user(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        """Verify user credentials and return user info"""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
        user = cursor.fetchone()
        conn.close()
        
        if user and bcrypt.checkpw(password.encode('utf-8'), user['password_hash'].encode('utf-8')):
            return dict(user)
        return None
    
    def get_user_by_id(self, user_id: int) -> Optional[Dict[str, Any]]:
        """Get user by ID"""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
        user = cursor.fetchone()
        conn.close()
        return dict(user) if user else None
    
    def update_user_api_key(self, user_id: int, api_key: str) -> bool:
        """Update or insert user API key"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "INSERT OR REPLACE INTO api_keys (user_id, encrypted_key) VALUES (?, ?)",
                (user_id, api_key)
            )
            conn.commit()
            conn.close()
            return True
        except Exception:
            return False
    
    def get_user_api_key(self, user_id: int) -> Optional[str]:
        """Get user's stored API key"""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT encrypted_key FROM api_keys WHERE user_id = ?", (user_id,))
        result = cursor.fetchone()
        conn.close()
        return result['encrypted_key'] if result else None
    
    # ==================== SESSION OPERATIONS ====================
    
    def create_session(self, user_id: int, title: str = "New Chat") -> int:
        """Create a new chat session"""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO sessions (user_id, title) VALUES (?, ?)",
            (user_id, title)
        )
        session_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return session_id
    
    def get_user_sessions(self, user_id: int) -> List[Dict[str, Any]]:
        """Get all sessions for a user"""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM sessions WHERE user_id = ? ORDER BY created_at DESC",
            (user_id,)
        )
        sessions = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return sessions
    
    def get_session(self, session_id: int) -> Optional[Dict[str, Any]]:
        """Get session by ID"""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM sessions WHERE id = ?", (session_id,))
        session = cursor.fetchone()
        conn.close()
        return dict(session) if session else None
    
    def update_session_humanize_mode(self, session_id: int, humanize: bool) -> bool:
        """Update session humanize mode"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE sessions SET humanize_mode = ? WHERE id = ?",
                (1 if humanize else 0, session_id)
            )
            conn.commit()
            conn.close()
            return True
        except Exception:
            return False
    
    def delete_session(self, session_id: int) -> bool:
        """Delete a session and all related messages and files"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cursor.execute("DELETE FROM files WHERE session_id = ?", (session_id,))
            cursor.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            conn.commit()
            conn.close()
            return True
        except Exception:
            return False
    
    # ==================== MESSAGE OPERATIONS ====================
    
    def add_message(self, session_id: int, role: str, content: str, sentiment: str = None) -> int:
        """Add a message to a session"""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO messages (session_id, role, content, sentiment) VALUES (?, ?, ?, ?)",
            (session_id, role, content, sentiment)
        )
        message_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return message_id
    
    def get_session_messages(self, session_id: int) -> List[Dict[str, Any]]:
        """Get all messages for a session"""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY created_at ASC",
            (session_id,)
        )
        messages = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return messages
    
    # ==================== FILE OPERATIONS ====================
    
    def add_file(self, user_id: int, session_id: int, filename: str, filepath: str, filetype: str) -> int:
        """Add a file record"""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO files (user_id, session_id, filename, filepath, filetype) VALUES (?, ?, ?, ?, ?)",
            (user_id, session_id, filename, filepath, filetype)
        )
        file_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return file_id
    
    def get_session_files(self, session_id: int) -> List[Dict[str, Any]]:
        """Get all files for a session"""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM files WHERE session_id = ? ORDER BY uploaded_at DESC",
            (session_id,)
        )
        files = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return files
    
    def get_user_files(self, user_id: int) -> List[Dict[str, Any]]:
        """Get all files for a user"""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM files WHERE user_id = ? ORDER BY uploaded_at DESC",
            (user_id,)
        )
        files = [dict(row) for row in cursor.fetchall()]
        conn.close()
        return files
    
    def delete_file(self, file_id: int) -> bool:
        """Delete a file record"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("DELETE FROM files WHERE id = ?", (file_id,))
            conn.commit()
            conn.close()
            return True
        except Exception:
            return False


# Global database instance
db = Database()
