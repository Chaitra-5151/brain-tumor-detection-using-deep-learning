import sqlite3
import os
from datetime import datetime
from config import DB_PATH
from logger import get_logger

logger = get_logger("database")

def init_db():
    """Initializes the SQLite database and creates the necessary tables."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # Users table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                role TEXT NOT NULL,
                full_name TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Predictions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                filename TEXT NOT NULL,
                prediction_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                original_path TEXT NOT NULL,
                heatmap_path TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)

        # Ensure migration for older database schemas
        cursor.execute("PRAGMA table_info(predictions)")
        existing_columns = [row[1] for row in cursor.fetchall()]
        if "user_id" not in existing_columns:
            cursor.execute("ALTER TABLE predictions ADD COLUMN user_id INTEGER")
            logger.info("Migrated predictions table to add user_id column.")

        conn.commit()
        conn.close()
        logger.info("Database initialized successfully at: %s", DB_PATH)
    except Exception as e:
        logger.error("Error initializing database: %s", str(e), exc_info=True)
        raise

def register_user(username, password, email, role, full_name):
    """Registers a new user (doctor or patient)."""
    try:
        init_db()
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO users (username, password, email, role, full_name)
            VALUES (?, ?, ?, ?, ?)
        """, (username, password, email, role, full_name))
        conn.commit()
        conn.close()
        logger.info("User registered: %s (%s)", username, role)
        return True
    except sqlite3.IntegrityError:
        logger.error("Username or email already exists")
        return False
    except Exception as e:
        logger.error("Error registering user: %s", str(e), exc_info=True)
        return False

def get_user_by_username(username):
    """Retrieves user by username."""
    try:
        init_db()
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return {
                "id": row["id"],
                "username": row["username"],
                "password": row["password"],
                "email": row["email"],
                "role": row["role"],
                "full_name": row["full_name"]
            }
        return None
    except Exception as e:
        logger.error("Error retrieving user: %s", str(e), exc_info=True)
        return None

def log_prediction(user_id, filename, prediction_class, confidence, original_path, heatmap_path):
    """Logs a single inference prediction to the database."""
    try:
        init_db()  # Ensure table exists
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute("""
            INSERT INTO predictions (user_id, filename, prediction_class, confidence, original_path, heatmap_path, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (user_id, filename, prediction_class, float(confidence), original_path, heatmap_path, timestamp))
        conn.commit()
        conn.close()
        logger.info("Logged prediction to DB: %s -> %s (%.2f%%)", filename, prediction_class, confidence * 100)
    except Exception as e:
        logger.error("Failed to log prediction to DB: %s", str(e), exc_info=True)

def get_prediction_history(user_id, limit=50):
    """Retrieves prediction logs for a specific user, ordered by latest first."""
    try:
        init_db()
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row  # Access columns by name
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM predictions WHERE user_id = ? ORDER BY timestamp DESC LIMIT ?", (user_id, limit))
        rows = cursor.fetchall()
        
        # Convert rows to a list of dicts
        history = []
        for row in rows:
            history.append({
                "id": row["id"],
                "filename": row["filename"],
                "prediction_class": row["prediction_class"],
                "confidence": row["confidence"],
                "original_path": os.path.basename(row["original_path"]),
                "heatmap_path": os.path.basename(row["heatmap_path"]),
                "timestamp": row["timestamp"]
            })
        
        conn.close()
        return history
    except Exception as e:
        logger.error("Error retrieving history: %s", str(e), exc_info=True)
        return []

def get_latest_prediction():
    """Retrieves the most recent prediction from the database."""
    try:
        init_db()
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 1")
        row = cursor.fetchone()
        conn.close()
        
        if row:
            # Extract filename and heatmap filename from full paths
            import os
            original_filename = os.path.basename(row["original_path"])
            heatmap_filename = os.path.basename(row["heatmap_path"])
            
            return {
                "id": row["id"],
                "prediction_class": row["prediction_class"],
                "confidence": row["confidence"],
                "original_filename": original_filename,
                "heatmap_filename": heatmap_filename,
                "timestamp": row["timestamp"]
            }
        return None
    except Exception as e:
        logger.error("Error retrieving latest prediction: %s", str(e), exc_info=True)
        return None
