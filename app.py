import os
import json
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash, session, jsonify, send_file
from werkzeug.utils import secure_filename
from functools import wraps
from datetime import datetime
from io import BytesIO

# ReportLab imports for PDF medical reports
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

import config
from logger import get_logger
from database import init_db, log_prediction, get_prediction_history, register_user, get_user_by_username, get_prediction_by_id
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

def generate_pdf_report(prediction):
    """Generates a professional clinical PDF report using ReportLab."""
    buffer = BytesIO()
    
    # Establish document layout (A4, 0.5-inch margins for compact professional data grid)
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )
    
    story = []
    styles = getSampleStyleSheet()
    
    # Custom colors matching our dark blue glass theme
    primary_color = colors.HexColor("#1e3a8a")     # Deep Royal Navy
    accent_color = colors.HexColor("#3b82f6")      # Electric Blue
    neutral_dark = colors.HexColor("#1e293b")      # Slate 800
    border_color = colors.HexColor("#cbd5e1")      # Slate 300
    
    # Custom PDF Styles
    title_style = ParagraphStyle(
        name="TitleStyle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=primary_color,
        spaceAfter=4,
        alignment=1  # Centered
    )
    subtitle_style = ParagraphStyle(
        name="SubtitleStyle",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#64748b"),
        spaceAfter=15,
        alignment=1
    )
    heading_style = ParagraphStyle(
        name="HeadingStyle",
        parent=styles["Heading2"],
        fontSize=12,
        leading=16,
        textColor=primary_color,
        spaceBefore=8,
        spaceAfter=8,
        fontName="Helvetica-Bold"
    )
    body_style = ParagraphStyle(
        name="BodyStyle",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        textColor=neutral_dark
    )
    bold_style = ParagraphStyle(
        name="BoldStyle",
        parent=body_style,
        fontName="Helvetica-Bold"
    )
    disclaimer_style = ParagraphStyle(
        name="DisclaimerStyle",
        parent=styles["Italic"],
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor("#64748b"),
        alignment=1
    )
    
    # 1. Report Title Header
    story.append(Paragraph("NEUROSCAN AI - CLINICAL DIAGNOSTIC REPORT", title_style))
    story.append(Paragraph("Clinical Decision Support System (CDSS) | MRI Classification Pipeline", subtitle_style))
    
    # Colored rule
    divider = Table([[""]], colWidths=[520], rowHeights=[2.5])
    divider.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), accent_color),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
    ]))
    story.append(divider)
    story.append(Spacer(1, 12))
    
    # 2. Patient / Scan Metadata Grid
    patient_id = prediction["filename"].split('_')[0][-6:] if '_' in prediction["filename"] else "1746321"
    meta_data = [
        [
            Paragraph("Patient Reference:", bold_style), Paragraph(f"Patient ID #NS-{patient_id}", body_style),
            Paragraph("Diagnosis Date:", bold_style), Paragraph(prediction["timestamp"], body_style)
        ],
        [
            Paragraph("Admitting Physician:", bold_style), Paragraph("Dr. Chaitra (Radiologist)", body_style),
            Paragraph("Registry Ref ID:", bold_style), Paragraph(f"DB-{prediction['id']}", body_style)
        ],
        [
            Paragraph("Imaging Modality:", bold_style), Paragraph("Brain MRI (Axial Slice)", body_style),
            Paragraph("Clinical Risk Level:", bold_style), Paragraph(f"<b>{prediction['risk_level']}</b>", body_style)
        ]
    ]
    meta_table = Table(meta_data, colWidths=[110, 150, 110, 150])
    meta_table.setStyle(TableStyle([
        ('GRID', (0,0), (-1,-1), 0.5, border_color),
        ('BACKGROUND', (0,0), (0,-1), colors.HexColor("#f8fafc")),
        ('BACKGROUND', (2,0), (2,-1), colors.HexColor("#f8fafc")),
        ('PADDING', (0,0), (-1,-1), 5),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))
    
    # 3. Tumor Diagnostics & Size Metrics Grid
    story.append(Paragraph("Quantitative Diagnostic Outputs", heading_style))
    conf_percent = f"{prediction['confidence'] * 100:.2f}%"
    tumor_size = f"{prediction['tumor_size_cm2']:.2f} cm²" if prediction['prediction_class'] != 'notumor' else "N/A"
    tumor_diam = f"{prediction['tumor_diameter_mm']:.1f} mm" if prediction['prediction_class'] != 'notumor' else "N/A"
    
    metrics_data = [
        [Paragraph("Detected Tumor Type", bold_style), Paragraph("Softmax Confidence", bold_style),
         Paragraph("Estimated Tumor Area", bold_style), Paragraph("Estimated Diameter", bold_style)],
        [Paragraph(prediction["prediction_class"].upper(), body_style), Paragraph(conf_percent, body_style),
         Paragraph(tumor_size, body_style), Paragraph(tumor_diam, body_style)]
    ]
    metrics_table = Table(metrics_data, colWidths=[130, 130, 130, 130])
    metrics_table.setStyle(TableStyle([
        ('GRID', (0,0), (-1,-1), 0.5, border_color),
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#f1f5f9")),
        ('PADDING', (0,0), (-1,-1), 6),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
    ]))
    story.append(metrics_table)
    story.append(Spacer(1, 10))
    
    # 4. MRI Visualization Plate (Original and Heatmap side-by-side)
    story.append(Paragraph("Spatial Tumor Localization (Grad-CAM Activation)", heading_style))
    img_w, img_h = 180, 180
    
    # Load actual image files from disk paths stored in the DB
    orig_path = prediction["original_path"]
    heat_path = prediction["heatmap_path"]
    
    if os.path.exists(orig_path) and os.path.exists(heat_path):
        try:
            orig_img = Image(orig_path, width=img_w, height=img_h)
            heat_img = Image(heat_path, width=img_w, height=img_h)
            
            img_table = Table([[orig_img, heat_img]], colWidths=[260, 260])
            img_table.setStyle(TableStyle([
                ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('BOTTOMPADDING', (0,0), (-1,-1), 5),
            ]))
            story.append(img_table)
            
            label_table = Table([[
                Paragraph("<b>Figure A:</b> Enhanced Axial MRI Scan", body_style),
                Paragraph("<b>Figure B:</b> Grad-CAM Activation Heatmap", body_style)
            ]], colWidths=[260, 260])
            label_table.setStyle(TableStyle([
                ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
            ]))
            story.append(label_table)
        except Exception as e:
            logger.error("Failed to render images in PDF: %s", str(e))
            story.append(Paragraph("<i>Error loading imaging plates. Please inspect source files on server.</i>", body_style))
    else:
        story.append(Paragraph("<i>MRI scans missing from server storage path. Image plates omitted.</i>", body_style))
        
    story.append(Spacer(1, 12))
    
    # 5. Clinical Recommendation Section
    story.append(Paragraph("Clinical Assessment & Physician Guidelines", heading_style))
    story.append(Paragraph(prediction["recommendation"], body_style))
    story.append(Spacer(1, 25))
    
    # 6. Disclaimer Footer
    story.append(Paragraph("<b>Disclaimer:</b> This document is generated as an assistant report by a Deep Learning Clinical Decision Support System (CDSS). This report does not represent a primary medical diagnosis or patient prescription. All imaging analyses, size estimations, and clinical recommendations must be validated and signed off by a certified specialist (Radiologist / Neurosurgeon) before clinical administration.", disclaimer_style))
    
    # Compile
    doc.build(story)
    buffer.seek(0)
    return buffer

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
        if user and user["password"] == password:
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
        if "file" not in request.files:
            flash("No file part in the request", "error")
            return redirect(request.url)
            
        file = request.files["file"]
        if file.filename == "":
            flash("No image selected for scanning", "error")
            return redirect(request.url)
            
        if file and allowed_file(file.filename):
            try:
                # Save uploaded file
                filename = secure_filename(file.filename)
                time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
                unique_filename = f"{time_str}_{filename}"
                filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_filename)
                file.save(filepath)
                
                logger.info("Saved upload image to %s", filepath)
                
                # Run inference & Grad-CAM heatmap generation with size details and recommendation text
                prediction_result = predict_mri(filepath, save_heatmap=True)
                
                # Log prediction to Database with all CDSS metrics
                heatmap_full_path = os.path.join(app.config["UPLOAD_FOLDER"], prediction_result["heatmap_filename"])
                log_prediction(
                    user_id=session["user_id"],
                    filename=prediction_result["original_filename"],
                    prediction_class=prediction_result["prediction_class"],
                    confidence=prediction_result["confidence"],
                    original_path=filepath,
                    heatmap_path=heatmap_full_path,
                    tumor_size_cm2=prediction_result["tumor_size_cm2"],
                    tumor_diameter_mm=prediction_result["tumor_diameter_mm"],
                    risk_level=prediction_result["risk_level"],
                    recommendation=prediction_result["recommendation"],
                    probabilities_json=json.dumps(prediction_result["class_probabilities"])
                )
                
                # Retrieve updated DB ID to pass to modal (for PDF link)
                latest = get_prediction_history(session["user_id"], limit=1)
                if latest:
                    prediction_result["id"] = latest[0]["id"]
                    
                logger.info("Prediction completed and logged successfully: %s", prediction_result["prediction_class"])
                
            except Exception as e:
                logger.error("Error during scanner submission: %s", str(e), exc_info=True)
                flash(f"Error processing image: {str(e)}", "error")
                return redirect(request.url)
        else:
            flash("Invalid file extension. Please upload a PNG, JPG, or JPEG image.", "error")
            return redirect(request.url)
            
    # Fetch recent scan history for the sidebar registry
    history = get_prediction_history(session["user_id"], limit=6)
    return render_template("scanner.html", prediction=prediction_result, history=history)

@app.route("/download-report/<int:prediction_id>")
@login_required
def download_report(prediction_id):
    """Generates and serves a downloadable PDF medical report for a prediction."""
    prediction = get_prediction_by_id(prediction_id)
    if not prediction:
        flash("Record not found in registry", "error")
        return redirect(url_for("scan_logs"))
        
    # Security check: verify logged record belongs to current session user
    if prediction["user_id"] != session["user_id"]:
        flash("Unauthorized access to requested diagnostic report", "error")
        return redirect(url_for("scan_logs"))
        
    try:
        pdf_buffer = generate_pdf_report(prediction)
        patient_id = prediction["filename"].split('_')[0][-6:] if '_' in prediction["filename"] else "1746321"
        return send_file(
            pdf_buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"NeuroScan_Report_#NS-{patient_id}.pdf"
        )
    except Exception as e:
        logger.error("Error generating PDF report: %s", str(e), exc_info=True)
        flash(f"Failed to generate report: {str(e)}", "error")
        return redirect(url_for("scan_logs"))

@app.route("/performance")
@login_required
def performance():
    """Dashboard showing active patient clinical decision support diagnostics."""
    # Get latest prediction for current user to default show in CDSS dashboard
    user_predictions = get_prediction_history(session["user_id"], limit=1)
    latest_prediction = user_predictions[0] if user_predictions else None
            
    return render_template(
        "dashboard.html", 
        latest_prediction=latest_prediction
    )

@app.route("/developer-metrics")
@login_required
def developer_metrics():
    """Developer view showing offline model evaluation metrics and training history."""
    plots_exist = {
        "history": os.path.exists(config.HISTORY_PLOT_PATH),
        "confusion": os.path.exists(config.CONFUSION_MATRIX_PATH),
        "roc": os.path.exists(config.ROC_CURVE_PATH)
    }
    
    classification_report_str = ""
    report_path = os.path.join(config.OUTPUT_DIR, "classification_report.txt")
    if os.path.exists(report_path):
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                classification_report_str = f.read()
        except Exception as e:
            logger.error("Failed to read classification report: %s", str(e))
            
    return render_template(
        "developer_metrics.html",
        plots_exist=plots_exist,
        classification_report=classification_report_str
    )

@app.route("/api/class-metrics")
@login_required
def api_class_metrics():
    """Serves the class-specific metrics JSON file for interactive Plotly charts."""
    json_path = os.path.join(config.OUTPUT_DIR, "class_metrics.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return jsonify(data)
        except Exception as e:
            logger.error("Failed to read metrics JSON: %s", str(e))
            return jsonify({"error": "Failed to read metrics file"}), 500
    return jsonify({"error": "Metrics JSON not found"}), 404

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
    app.run(host="0.0.0.0", port=5000, debug=True, use_reloader=False)
