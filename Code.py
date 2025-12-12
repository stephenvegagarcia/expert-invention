import os
import uuid
import logging
from datetime import datetime
from werkzeug.utils import secure_filename

import cv2
import numpy as np
from flask import Flask, request, render_template_string, send_from_directory, jsonify, abort
from skimage.filters.rank import entropy
from skimage.morphology import disk
from skimage import img_as_ubyte

# ==========================================
# CONFIGURATION & SETUP
# ==========================================
app = Flask(__name__)

# Limits and allowed filetypes
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'webp'}
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB upload limit

# We create a folder to hold images automatically
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static_files')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ==========================================
# HTML TEMPLATE (unchanged except for small safety note)
# ==========================================
HTML_TEMPLATE = """..."""  # keep your previous HTML here (omitted for brevity in this snippet)
# (When you paste this file, include the full HTML_TEMPLATE content from your original file.)

# ==========================================
# UTILITIES
# ==========================================

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def unique_filename(filename):
    # secure_filename and prefix with timestamp+uuid so collisions are unlikely
    fn = secure_filename(filename)
    prefix = datetime.utcnow().strftime("%Y%m%d%H%M%S")
    uid = uuid.uuid4().hex[:8]
    return f"{prefix}_{uid}_{fn}"

# ==========================================
# IMAGE PROCESSING ENGINES (improved)
# ==========================================

def process_space_entropy(filepath, save_path):
    """
    Uses local entropy to highlight structure (stars/objects) vs noise.
    Returns (success: bool, message: str)
    """
    img = cv2.imread(filepath)
    if img is None:
        return False, "Could not read input image."

    try:
        # 1. Enhance Contrast (CLAHE)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        enhanced = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

        # 2. Calculate Entropy (local)
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        # skimage.rank.entropy expects a uint8 image
        gray_u8 = img_as_ubyte(gray) if gray.dtype != np.uint8 else gray
        entr_img = entropy(gray_u8, disk(3))

        # Normalize entropy to 0-255 (uint8)
        entr_norm = cv2.normalize(entr_img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX)
        entr_norm = entr_norm.astype(np.uint8)

        # 3. Build mask for STRUCTURE (low entropy -> structure)
        # We threshold on entropy; lower values indicate more order (structures like stars)
        # Use THRESH_BINARY_INV so structure=255
        _, mask_struct = cv2.threshold(entr_norm, 120, 255, cv2.THRESH_BINARY_INV)

        # 4. Build colored overlay and blend where structure is present
        colored_map = cv2.applyColorMap(gray, cv2.COLORMAP_OCEAN)
        overlay = cv2.addWeighted(enhanced, 0.4, colored_map, 0.6, 0)

        # Use mask_struct to select between enhanced (structure) and overlay (noise)
        mask_3c = cv2.merge([mask_struct, mask_struct, mask_struct])
        final = np.where(mask_3c == 255, enhanced, overlay).astype(np.uint8)

        # Optionally add subtle glow for detected structures
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        glow = cv2.dilate(mask_struct, kernel, iterations=2)
        if np.any(glow):
            glow_3c = cv2.merge([glow, glow, glow])
            final = cv2.addWeighted(final, 0.9, colored_map, 0.1, 0)

        success = cv2.imwrite(save_path, final)
        if not success:
            return False, "Failed to write output image."
        return True, "Entropy map generated."
    except Exception as e:
        logger.exception("process_space_entropy failed")
        return False, f"Processing error: {str(e)}"

def process_geology_spectral(filepath, save_path):
    """
    Uses HSV spectral heuristics to highlight gold-like and metallic signatures.
    Returns (success: bool, message: str)
    """
    img = cv2.imread(filepath)
    if img is None:
        return False, "Could not read input image."

    try:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        # 1. Gold Filter (Yellow/Orange Hue + High Saturation)
        lower_gold = np.array([10, 80, 80], dtype=np.uint8)
        upper_gold = np.array([35, 255, 255], dtype=np.uint8)
        mask_gold = cv2.inRange(hsv, lower_gold, upper_gold)

        # 2. Silver/Glint Filter (Low Saturation + High Value)
        lower_glint = np.array([0, 0, 200], dtype=np.uint8)
        upper_glint = np.array([180, 60, 255], dtype=np.uint8)
        mask_glint = cv2.inRange(hsv, lower_glint, upper_glint)

        # 3. Edge Detection (on grayscale)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)

        # 4. Visualization
        base = cv2.addWeighted(img, 0.3, np.zeros_like(img), 0.7, 0)

        # Paint detections (BGR)
        base[mask_gold > 0] = [0, 215, 255]   # Gold-ish (BGR)
        base[mask_glint > 0] = [200, 200, 200]  # Light gray for glint
        base[edges > 0] = [0, 255, 0]         # Green: geometry

        # Add Text Labels when detections exist
        y = 40
        if np.any(mask_gold):
            cv2.putText(base, "GOLD SIGNATURE", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 215, 255), 2)
            y += 40
        if np.any(mask_glint):
            cv2.putText(base, "METALLIC GLINT", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)

        success = cv2.imwrite(save_path, base)
        if not success:
            return False, "Failed to write output image."
        return True, "Spectral analysis complete."
    except Exception as e:
        logger.exception("process_geology_spectral failed")
        return False, f"Processing error: {str(e)}"

# ==========================================
# FLASK ROUTES (hardened)
# ==========================================

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': f'File type not allowed. Allowed: {sorted(ALLOWED_EXTENSIONS)}'}), 400

    filename = unique_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    try:
        file.save(filepath)
    except Exception as e:
        logger.exception("Failed to save upload")
        return jsonify({'error': 'Failed to save file'}), 500

    return jsonify({'filename': filename, 'url': f'/files/{filename}'})

@app.route('/scan/<mode>/<filename>')
def scan_image(mode, filename):
    # Validate mode
    if mode not in ('space', 'geo'):
        return jsonify({'error': 'Unknown scan mode'}), 400

    # Prevent path traversal - send_from_directory will handle but we also ensure safe filename
    safe = secure_filename(filename)
    if safe != filename:
        return jsonify({'error': 'Invalid filename'}), 400

    original_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(original_path):
        return jsonify({'error': 'Original file not found'}), 404

    processed_filename = f"{mode}_{filename}"
    processed_path = os.path.join(app.config['UPLOAD_FOLDER'], processed_filename)

    if mode == 'space':
        ok, msg = process_space_entropy(original_path, processed_path)
    else:
        ok, msg = process_geology_spectral(original_path, processed_path)

    if not ok:
        return jsonify({'error': msg}), 500

    return jsonify({'url': f'/files/{processed_filename}', 'message': msg})

@app.route('/files/<path:filename>')
def serve_file(filename):
    # send_from_directory prevents access outside the folder
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename, as_attachment=False)

# Helpful error handlers
@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large (max 16 MB)'}), 413

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Not found'}), 404

# ==========================================
# RUN
# ==========================================
if __name__ == '__main__':
    logger.info("----------------------------------------------------------------")
    logger.info(" QUANTUM SCANNER ACTIVE")
    logger.info(" Access the interface at: http://127.0.0.1:5000")
    logger.info("----------------------------------------------------------------")
    # NOTE: for a headless server, use opencv-python-headless in your environment
    app.run(host='0.0.0.0', port=5000, debug=True)
