"""
Setup script to create demo users for testing
"""
import sqlite3
import os
from config import DB_PATH
from database import init_db, register_user

if __name__ == "__main__":
    # Initialize database
    init_db()
    
    # Create demo users
    demo_users = [
        ("doctor_user", "password123", "doctor@neuroscan.com", "doctor", "Dr. Sarah Johnson"),
        ("patient_user", "password123", "patient@neuroscan.com", "patient", "John Smith"),
    ]
    
    for username, password, email, role, full_name in demo_users:
        if register_user(username, password, email, role, full_name):
            print(f"✓ Created {role}: {username}")
        else:
            print(f"✗ User {username} already exists or error occurred")
    
    print("\nDemo users ready!")
    print("Login credentials:")
    print("  Doctor:  doctor_user / password123")
    print("  Patient: patient_user / password123")
