import os
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash, session
from werkzeug.utils import secure_filename
from functools import wraps

import config
from logger import get_logger
from database import init_db, log_prediction, get_prediction_history, register_user, get_user_by_username
from predict import predict_mri

# Set up logger
logger = get_logger("app")

# Initialize Flask
app = Flask(__name__)
app.secret_key = "neuros_scan_secret_key_2026"
app.config["UPLOAD_FOLDER"] = config.UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload size

# Helper function to check allowed extensions
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def login_required(f):
    """Decorator to require login for routes."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login first", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function

@app.route("/", methods=["GET"])
def index_redirect():
    """Redirect to login if not authenticated, otherwise to scanner."""
    if "user_id" not in session:
        return redirect(url_for("login"))
    return redirect(url_for("scanner"))

@app.route("/login", methods=["GET", "POST"])
def login():
    """Login page for doctors and patients."""
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        if not username or not password:
            flash("Username and password are required", "error")
            return redirect(url_for("login"))
        
        user = get_user_by_username(username)
        if user and user["password"] == password:  # In production, use hashed passwords
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["role"] = user["role"]
            session["full_name"] = user["full_name"]
            logger.info("User logged in: %s (%s)", username, user["role"])
            flash(f"Welcome, {user['full_name']}!", "success")
            return redirect(url_for("scanner"))
        else:
            flash("Invalid username or password", "error")
            logger.warning("Failed login attempt for username: %s", username)
    
    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    """Registration page for new doctors and patients."""
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        confirm_password = request.form.get("confirm_password")
        email = request.form.get("email")
        full_name = request.form.get("full_name")
        role = request.form.get("role")
        
        # Validation
        if not all([username, password, confirm_password, email, full_name, role]):
            flash("All fields are required", "error")
            return redirect(url_for("register"))
        
        if password != confirm_password:
            flash("Passwords do not match", "error")
            return redirect(url_for("register"))
        
        if len(password) < 6:
            flash("Password must be at least 6 characters", "error")
            return redirect(url_for("register"))
        
        if role not in ["doctor", "patient"]:
            flash("Invalid role selected", "error")
            return redirect(url_for("register"))
        
        if register_user(username, password, email, role, full_name):
            flash("Registration successful! Please login.", "success")
            return redirect(url_for("login"))
        else:
            flash("Username or email already exists", "error")
    
    return render_template("register.html")

@app.route("/logout")
def logout():
    """Logout the current user."""
    username = session.get("username", "User")
    session.clear()
    flash(f"Goodbye, {username}!", "success")
    return redirect(url_for("login"))

@app.route("/scanner", methods=["GET", "POST"])
@login_required
def scanner():
    """MRI Scanner page for uploading and analyzing images."""
    prediction_result = None
    
    if request.method == "POST":
        # Check if file part exists
        if "file" not in request.files:
            flash("No file part in the request", "error")
            return redirect(request.url)
            
        file = request.files["file"]
        
        # If user does not select a file, browser submits an empty file without a filename
        if file.filename == "":
            flash("No image selected for scanning", "error")
            return redirect(request.url)
            
        if file and allowed_file(file.filename):
            try:
                # Save uploaded file
                filename = secure_filename(file.filename)
                
                # Append timestamp or UUID to filename to prevent caching/overwrites
                from datetime import datetime
                time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                unique_filename = f"{time_str}_{filename}"
                filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
                file.save(filepath)
                
                logger.info("Saved upload image to %s", filepath)
                
                # Run inference & Grad-CAM heatmap generation
                prediction_result = predict_mri(filepath, save_heatmap=True)
                logger.info("Model predicted: %s with confidence %.4f", prediction_result["prediction_class"], prediction_result["confidence"])
                
                # Log prediction to Database with user_id
                heatmap_full_path = os.path.join(app.config["UPLOAD_FOLDER"], prediction_result["heatmap_filename"])
                log_prediction(
                    user_id=session["user_id"],
                    filename=prediction_result["original_filename"],
                    prediction_class=prediction_result["prediction_class"],
                    confidence=prediction_result["confidence"],
                    original_path=filepath,
                    heatmap_path=heatmap_full_path
                )
                
                logger.info("Prediction logged to database: %s", prediction_result)
                
            except Exception as e:
                logger.error("Error during scanner submission: %s", str(e), exc_info=True)
                flash(f"Error processing image: {str(e)}", "error")
                return redirect(request.url)
        else:
            flash("Invalid file extension. Please upload a PNG, JPG, or JPEG image.", "error")
            return redirect(request.url)
            
    return render_template("scanner.html", prediction=prediction_result)

@app.route("/performance")
@login_required
def performance():
    """Dashboard showing model performance and tumor-specific diagnostics."""
    # Check if files exist to render them in UI
    plots_exist = {
        "history": os.path.exists(config.HISTORY_PLOT_PATH),
        "confusion": os.path.exists(config.CONFUSION_MATRIX_PATH),
        "roc": os.path.exists(config.ROC_CURVE_PATH)
    }
    
    # Read classification report text if it exists
    classification_report_str = ""
    report_path = os.path.join(config.OUTPUT_DIR, "classification_report.txt")
    if os.path.exists(report_path):
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                classification_report_str = f.read()
        except Exception as e:
            logger.error("Failed to read classification report: %s", str(e))
    
    # Get latest prediction for current user to display tumor-specific information
    user_predictions = get_prediction_history(session["user_id"], limit=1)
    latest_prediction = user_predictions[0] if user_predictions else None
            
    return render_template(
        "dashboard.html", 
        plots_exist=plots_exist, 
        classification_report=classification_report_str,
        latest_prediction=latest_prediction
    )

@app.route("/scan-logs")
@login_required
def scan_logs():
    """Scan history for the current user."""
    scan_history = get_prediction_history(session["user_id"], limit=50)
    return render_template("history.html", history=scan_history)

@app.route("/output/<path:filename>")
@login_required
def serve_output(filename):
    """Route to serve model training & evaluation plots from the output folder."""
    return send_from_directory(config.OUTPUT_DIR, filename)

if __name__ == "__main__":
    # Initialize the database
    init_db()
    
    # Start Flask dev server
    logger.info("Starting NeuroScan AI web application...")
    app.run(host="0.0.0.0", port=5000, debug=True)
