"""
File handler utilities for the RAG AI Agent
"""

import os
import shutil
import tempfile
from typing import List, Dict, Any, Optional
from datetime import datetime


def get_user_data_dir(user_id: int) -> str:
    """Get user-specific data directory"""
    user_dir = f"user_data/user_{user_id}"
    os.makedirs(user_dir, exist_ok=True)
    return user_dir


def get_user_vector_db_dir(user_id: int) -> str:
    """Get user-specific vector database directory"""
    vector_dir = f"vector_db/user_{user_id}"
    os.makedirs(vector_dir, exist_ok=True)
    return vector_dir


def save_uploaded_file(uploaded_file, user_id: int) -> str:
    """Save an uploaded file to user's data directory"""
    user_dir = get_user_data_dir(user_id)
    file_path = os.path.join(user_dir, uploaded_file.name)
    
    with open(file_path, 'wb') as f:
        f.write(uploaded_file.getbuffer())
    
    return file_path


def delete_user_data(user_id: int) -> bool:
    """Delete all user data"""
    try:
        user_dir = f"user_data/user_{user_id}"
        vector_dir = f"vector_db/user_{user_id}"
        
        if os.path.exists(user_dir):
            shutil.rmtree(user_dir)
        
        if os.path.exists(vector_dir):
            shutil.rmtree(vector_dir)
        
        return True
    except Exception as e:
        print(f"Error deleting user data: {e}")
        return False


def get_file_info(file_path: str) -> Dict[str, Any]:
    """Get file information"""
    if not os.path.exists(file_path):
        return {}
    
    stat = os.stat(file_path)
    return {
        'name': os.path.basename(file_path),
        'path': file_path,
        'size': stat.st_size,
        'size_mb': round(stat.st_size / (1024 * 1024), 2),
        'modified': datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S'),
        'extension': os.path.splitext(file_path)[1].lower()
    }


def list_user_files(user_id: int) -> List[Dict[str, Any]]:
    """List all files for a user"""
    user_dir = get_user_data_dir(user_id)
    
    if not os.path.exists(user_dir):
        return []
    
    files = []
    for filename in os.listdir(user_dir):
        file_path = os.path.join(user_dir, filename)
        if os.path.isfile(file_path):
            files.append(get_file_info(file_path))
    
    return sorted(files, key=lambda x: x['modified'], reverse=True)


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"


def get_allowed_file_types() -> List[str]:
    """Get list of allowed file extensions"""
    return ['pdf', 'png', 'jpg', 'jpeg', 'txt', 'csv', 'json', 'md']


def is_allowed_file(filename: str) -> bool:
    """Check if file type is allowed"""
    ext = os.path.splitext(filename)[1].lower().strip('.')
    return ext in get_allowed_file_types()
