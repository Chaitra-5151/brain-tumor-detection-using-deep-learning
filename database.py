import sqlite3
import os
import json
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
                tumor_size_cm2 REAL,
                tumor_diameter_mm REAL,
                risk_level TEXT,
                recommendation TEXT,
                probabilities_json TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        """)

        # Ensure migration for older database schemas
        cursor.execute("PRAGMA table_info(predictions)")
        existing_columns = [row[1] for row in cursor.fetchall()]
        
        migrations = {
            "user_id": "ALTER TABLE predictions ADD COLUMN user_id INTEGER",
            "tumor_size_cm2": "ALTER TABLE predictions ADD COLUMN tumor_size_cm2 REAL",
            "tumor_diameter_mm": "ALTER TABLE predictions ADD COLUMN tumor_diameter_mm REAL",
            "risk_level": "ALTER TABLE predictions ADD COLUMN risk_level TEXT",
            "recommendation": "ALTER TABLE predictions ADD COLUMN recommendation TEXT",
            "probabilities_json": "ALTER TABLE predictions ADD COLUMN probabilities_json TEXT"
        }
        
        for col, query in migrations.items():
            if col not in existing_columns:
                cursor.execute(query)
                logger.info("Migrated predictions table to add %s column.", col)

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

def log_prediction(user_id, filename, prediction_class, confidence, original_path, heatmap_path, tumor_size_cm2=0.0, tumor_diameter_mm=0.0, risk_level="", recommendation="", probabilities_json=""):
    """Logs a single inference prediction to the database."""
    try:
        init_db()  # Ensure table exists
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute("""
            INSERT INTO predictions (user_id, filename, prediction_class, confidence, original_path, heatmap_path, tumor_size_cm2, tumor_diameter_mm, risk_level, recommendation, probabilities_json, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (user_id, filename, prediction_class, float(confidence), original_path, heatmap_path, float(tumor_size_cm2), float(tumor_diameter_mm), risk_level, recommendation, probabilities_json, timestamp))
        conn.commit()
        conn.close()
        logger.info("Logged prediction to DB: %s -> %s (%.2f%%)", filename, prediction_class, confidence * 100)
    except Exception as e:
        logger.error("Failed to log prediction to DB: %s", str(e), exc_info=True)

def _parse_probabilities(row):
    """Internal helper to safely parse probability array from row dictionary."""
    class_names = ["glioma", "meningioma", "notumor", "pituitary"]
    try:
        if "probabilities_json" in row.keys() and row["probabilities_json"]:
            probs = json.loads(row["probabilities_json"])
            if len(probs) == len(class_names):
                return [float(x) for x in probs]
    except Exception:
        pass
        
    # Fallback to reconstructing from predicted class and confidence
    try:
        conf = float(row["confidence"])
        rem = (1.0 - conf) / 3.0
        idx = class_names.index(row["prediction_class"]) if row["prediction_class"] in class_names else 0
        probs = [rem] * 4
        probs[idx] = conf
        return probs
    except Exception:
        return [0.25, 0.25, 0.25, 0.25]

def _calculate_clinical_math(pred_class, size):
    """Calculates patient-specific recovery probability and recurrence risk based on tumor type and size."""
    pred_class = pred_class.lower()
    if pred_class == "glioma":
        recovery_prob = max(25.0, 85.0 - size * 5.0)
        recurrence_risk = min(90.0, 15.0 + size * 8.0)
    elif pred_class == "meningioma":
        recovery_prob = max(65.0, 95.0 - size * 2.0)
        recurrence_risk = min(35.0, 5.0 + size * 3.0)
    elif pred_class == "pituitary":
        recovery_prob = max(75.0, 98.0 - size * 1.5)
        recurrence_risk = min(25.0, 3.0 + size * 2.0)
    else:
        recovery_prob = 100.0
        recurrence_risk = 0.0
    return round(recovery_prob, 2), round(recurrence_risk, 2)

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
            size = row["tumor_size_cm2"] if "tumor_size_cm2" in row.keys() and row["tumor_size_cm2"] is not None else 0.0
            rec_prob, rec_risk = _calculate_clinical_math(row["prediction_class"], size)
            history.append({
                "id": row["id"],
                "filename": row["filename"],
                "prediction_class": row["prediction_class"],
                "confidence": row["confidence"],
                "original_path": os.path.basename(row["original_path"]),
                "heatmap_path": os.path.basename(row["heatmap_path"]),
                "original_filename": os.path.basename(row["original_path"]),
                "heatmap_filename": os.path.basename(row["heatmap_path"]),
                "tumor_size_cm2": size,
                "tumor_diameter_mm": row["tumor_diameter_mm"] if "tumor_diameter_mm" in row.keys() and row["tumor_diameter_mm"] is not None else 0.0,
                "risk_level": row["risk_level"] if "risk_level" in row.keys() and row["risk_level"] is not None else "N/A",
                "recommendation": row["recommendation"] if "recommendation" in row.keys() and row["recommendation"] is not None else "N/A",
                "class_probabilities": _parse_probabilities(row),
                "recovery_probability": rec_prob,
                "recurrence_risk": rec_risk,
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
            original_filename = os.path.basename(row["original_path"])
            heatmap_filename = os.path.basename(row["heatmap_path"])
            size = row["tumor_size_cm2"] if "tumor_size_cm2" in row.keys() and row["tumor_size_cm2"] is not None else 0.0
            rec_prob, rec_risk = _calculate_clinical_math(row["prediction_class"], size)
            
            return {
                "id": row["id"],
                "prediction_class": row["prediction_class"],
                "confidence": row["confidence"],
                "original_filename": original_filename,
                "heatmap_filename": heatmap_filename,
                "tumor_size_cm2": size,
                "tumor_diameter_mm": row["tumor_diameter_mm"] if "tumor_diameter_mm" in row.keys() and row["tumor_diameter_mm"] is not None else 0.0,
                "risk_level": row["risk_level"] if "risk_level" in row.keys() and row["risk_level"] is not None else "N/A",
                "recommendation": row["recommendation"] if "recommendation" in row.keys() and row["recommendation"] is not None else "N/A",
                "class_probabilities": _parse_probabilities(row),
                "recovery_probability": rec_prob,
                "recurrence_risk": rec_risk,
                "timestamp": row["timestamp"]
            }
        return None
    except Exception as e:
        logger.error("Error retrieving latest prediction: %s", str(e), exc_info=True)
        return None

def get_prediction_by_id(prediction_id):
    """Retrieves a single prediction record by its database ID."""
    try:
        init_db()
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM predictions WHERE id = ?", (prediction_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            size = row["tumor_size_cm2"] if "tumor_size_cm2" in row.keys() and row["tumor_size_cm2"] is not None else 0.0
            rec_prob, rec_risk = _calculate_clinical_math(row["prediction_class"], size)
            return {
                "id": row["id"],
                "user_id": row["user_id"],
                "filename": row["filename"],
                "prediction_class": row["prediction_class"],
                "confidence": row["confidence"],
                "original_path": row["original_path"],
                "heatmap_path": row["heatmap_path"],
                "original_filename": os.path.basename(row["original_path"]),
                "heatmap_filename": os.path.basename(row["heatmap_path"]),
                "tumor_size_cm2": size,
                "tumor_diameter_mm": row["tumor_diameter_mm"] if "tumor_diameter_mm" in row.keys() and row["tumor_diameter_mm"] is not None else 0.0,
                "risk_level": row["risk_level"] if "risk_level" in row.keys() and row["risk_level"] is not None else "N/A",
                "recommendation": row["recommendation"] if "recommendation" in row.keys() and row["recommendation"] is not None else "N/A",
                "class_probabilities": _parse_probabilities(row),
                "recovery_probability": rec_prob,
                "recurrence_risk": rec_risk,
                "timestamp": row["timestamp"]
            }
        return None
    except Exception as e:
        logger.error("Error retrieving prediction by ID: %s", str(e), exc_info=True)
        return None
