from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from PIL import Image, ImageEnhance, ImageFilter
import cv2
import numpy as np
import torch
import os
import uuid
from datetime import datetime
from transformers import TrOCRProcessorX, VisionEncoderDecoderModel
import io
import base64
from docx import Document
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet

app = Flask(__name__)
CORS(app)
# Configuration
UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
EXPORT_FOLDER = "exports"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)
os.makedirs(EXPORT_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB limit
# Initialize model and processor
print("Loading TrOCR model...")
try:
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-large-handwritten")
    model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-large-handwritten")
    print("✓ Loaded TrOCR large handwritten model")
except Exception as e:
    print(f"Failed to load large model: {e}, falling back to base model")
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    model = VisionencoderdecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
    print("✓ Loaded TrOCR base handwritten model")
# Use GPU if available
device = "cuda:9" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"✓ Using device: {device}")
# ==================== ROUTES ====================
# Serve frontend at root - ONLY THIS '/' ROUTE
@app.route('/')
def serve_frontend():
    return send_file('ne.html')
@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy', 
        'model_loaded': True, 
        'device': device,
        'version': 'multi-line-detection-v1'
    })
@app.route('/upload/', methods=['POST'])
def upload_file():
    """Upload endpoint with enhanced multi-line detection"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400   
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    try:
        session_id = str(uuid.uuid4())[:8]
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")        
        image_bytes = file.read()
        if len(image_bytes) == 0:
            return jsonify({'error': 'Empty file'}), 400
        # Save original
        original_filename = f"{timestamp}_{session_id}_original.png"
        original_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
        with open(original_path, 'wb') as f:
            f.write(image_bytes)       
        # Preprocessing
        gray, original = multi_line_preprocessing(image_bytes)       
        # Robust line segmentation
        lines = robust_line_segmentation(gray)       
        print(f"🔍 Processing {len(lines)} detected lines...")              
        # Recognize each line
        recognized_texts = []
        for i, (y, x, w, h) in enumerate(lines):
            try:
                # Extract line image
                y1, y2 = max(0, y), min(original.shape[0], y + h)
                x1, x2 = max(0, x), min(original.shape[1], x + w)               
                line_img = original[y1:y2, x1:x2]               
                if line_img.size == 0:
                    recognized_texts.append("")
                    continue               
                text = recognize_text_accurate(line_img)
                recognized_texts.append(text)
                print(f"Line {i+1}: '{text}'")               
            except Exception as e:
                print(f"Line {i+1} error: {str(e)}")
                recognized_texts.append("")        
        # Combine results
        valid_texts = [text for text in recognized_texts if text.strip()]
        full_text = "\n".join(valid_texts) if valid_texts else "No text detected"       
        # Create visualization
        viz_img = create_multi_line_visualization(original, lines, recognized_texts)
        viz_filename = f"{timestamp}_{session_id}_viz.png"
        viz_path = os.path.join(RESULTS_FOLDER, viz_filename)
        cv2.imwrite(viz_path, viz_img)
        # Base64 for frontend
        _, viz_buffer = cv2.imencode('.png', viz_img)
        viz_base64 = base64.b64encode(viz_buffer).decode('utf-8')
        response_data = {
            'text': full_text,
            'timestamp': timestamp,
            'session_id': session_id,
            'lines_detected': len(lines),
            'lines_recognized': len(valid_texts),
            'line_texts': recognized_texts,
            'viz_url': f'/results/{viz_filename}',
            'viz_base64': f"data:image/png;base64,{viz_base64}",
            'status': 'success'
        }
        return jsonify(response_data)  
    except Exception as e:
        print(f"Server error: {str(e)}")
        return jsonify({'error': str(e)}), 500
@app.route('/results/<filename>')
def get_result_file(filename):
    """Serve result files"""
    try:
        return send_file(os.path.join(RESULTS_FOLDER, filename))
    except FileNotFoundError:
        return jsonify({'error': 'File not found'}), 404
@app.route('/export/', methods=['POST', 'OPTIONS'])
def export_file():
    # Handle browser preflight
    if request.method == 'OPTIONS':
        return jsonify({"message": "OK"}), 200    
    data = request.json
    if not data:
        return jsonify({"error": "No data received"}), 400   
    text = data.get("text", "").strip()
    export_type = data.get("type", "")
    timestamp = data.get("timestamp", "")  
    if text == "" or export_type == "":
        return jsonify({"error": "Missing text or export type"}), 400   
    filename = f"ocr_export_{timestamp}.{export_type}"
    filepath = os.path.join(EXPORT_FOLDER, filename)   
    # -------------------- PDF EXPORT --------------------
    if export_type == "pdf":
        styles = getSampleStyleSheet()
        pdf = SimpleDocTemplate(filepath)
        formatted = text.replace("\n", "<br/>")
        story = [Paragraph(formatted, styles["Normal"])]
        pdf.build(story)   
    # -------------------- DOCX EXPORT --------------------
    elif export_type == "docx":
        doc = Document()
        for line in text.split("\n"):
            doc.add_paragraph(line)
        doc.save(filepath)    
    else:
        return jsonify({"error": "Invalid export type"}), 400   
    return send_file(filepath, as_attachment=True)
# ==================== HELPER FUNCTIONS ====================
def multi_line_preprocessing(image_bytes):
    """Preprocessing optimized for multi-line text detection"""
    try:
        # Convert to PIL first
        image_pil = Image.open(io.BytesIO(image_bytes)).convert("p")      
        # Convert to RGB if needed
        if image_pil.mode != 'RGB':
            image_pil = image_pil.convert('RGB')        
        # Resize if image is too large but maintain aspect ratio
        max_dimension = 1200
        if max(image_pil.size) > max_dimension:
            ratio = max_dimension / max(image_pil.size)
            new_size = (int(image_pil.width * ratio), int(image_pil.height * ratio))
            image_pil = image_pil.resize(new_size, Image.Resampling.LANCZOS)
            print(f"Resized image to {new_size}")       
        # Convert to OpenCV
        cv_image = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)        
        # Gentle denoising to preserve text structure
        gray = cv2.fastNlMeansDenoising(gray, None, 15, 7, 21)        
        # Moderate contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)       
        return gray, cv_image       
    except Exception as e:
        raise ValueError(f"Preprocessing failed: {str(e)}")
def robust_line_segmentation(gray):
    """Robust line segmentation that detects multiple lines"""
    # Create binary image with adaptive threshold
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                  cv2.THRESH_BINARY_INV, 11, 4)   
    # Remove very small noise
    kernel_clean = np.ones((1, 1), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_clean)   
    # METHOD 1: Horizontal projection (primary method)
    horizontal_proj = np.sum(binary, axis=1)   
    # Smooth the projection to detect lines better
    kernel_size = 5
    kernel_smooth = np.ones(kernel_size) / kernel_size
    smoothed_proj = np.convolve(horizontal_proj, kernel_smooth, mode='same')   
    # Find peaks and valleys in the projection
    lines = []
    in_line = False
    line_start = 0
    line_threshold = np.max(smoothed_proj) * 0.03  # Lower threshold for sensitivity   
    for i, value in enumerate(smoothed_proj):
        if not in_line and value > line_threshold:
            line_start = i
            in_line = True
        elif in_line and value <= line_threshold:
            line_end = i
            line_height = line_end - line_start           
            # Very permissive height range for multi-line detection
            if 8 <= line_height <= 150:  # Wide range to catch all text lines
                # Get horizontal bounds for this line region
                line_region = binary[line_start:line_end, :]
                horizontal_sum = np.sum(line_region, axis=0)
                non_zero_cols = np.where(horizontal_sum > 0)[0]               
                if len(non_zero_cols) > 0:
                    start_x = max(0, non_zero_cols[0] - 8)
                    end_x = min(binary.shape[1], non_zero_cols[-1] + 8)
                    width = end_x - start_x                   
                    # Very permissive width criteria
                    if width >= 25:  # Reduced minimum width
                        # Add small vertical padding
                        padding_v = max(2, line_height // 10)
                        y_start = max(0, line_start - padding_v)
                        y_end = min(binary.shape[0], line_end + padding_v)
                        final_height = y_end - y_start                       
                        lines.append((y_start, start_x, width, final_height))           
            in_line = False   
    # METHOD 2: Morphological operations for line detection
    if len(lines) < 2:  # If projection didn't find enough lines
        print("Using morphological method as backup...")
        # Create horizontal kernel to connect text in lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        morphed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, horizontal_kernel)       
        # Find contours in morphed image
        contours, _ = cv2.findContours(morphed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)       
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            # Very permissive criteria for lines
            if h >= 6 and w >= 20 and h < gray.shape[0] * 0.8:
                lines.append((y, x, w, h))  
    # METHOD 3: Direct contour detection (most sensitive)
    if len(lines) < 2:
        print("Using direct contour detection...")
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)       
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            # Even more permissive criteria
            if h >= 5 and w >= 15:  # Minimal criteria
                # Check if this might be text (basic aspect ratio check)
                aspect_ratio = w / h if h > 0 else 0
                if 0.5 <= aspect_ratio <= 20:  # Reasonable text aspect ratio
                    lines.append((y, x, w, h))    
    # Sort lines by Y coordinate and remove duplicates
    lines = sorted(lines, key=lambda x: x[0])
    lines = merge_overlapping_lines(lines)   
    print(f"✓ Detected {len(lines)} potential text lines")  
    # Debug: Print line positions
    for i, (y, x, w, h) in enumerate(lines):
        print(f"Line {i+1}: y={y}, h={h}, x={x}, w={w}")    
    return lines
def merge_overlapping_lines(lines, overlap_threshold=0.3):
    """Merge lines that overlap significantly"""
    if len(lines) <= 1:
        return lines   
    merged = []
    current = list(lines[0])   
    for i in range(1, len(lines)):
        y, x, w, h = lines[i]
        current_bottom = current[0] + current[3]        
        # Calculate overlap percentage
        overlap = min(current_bottom, y + h) - max(current[0], y)
        min_height = min(current[3], h)        
        # Merge if significant overlap
        if overlap >= overlap_threshold * min_height:
            # Merge the lines
            new_y = min(current[0], y)
            new_bottom = max(current_bottom, y + h)
            new_height = new_bottom - new_y          
            new_x = min(current[1], x)
            new_right = max(current[1] + current[2], x + w)
            new_width = new_right - new_x           
            current = [new_y, new_x, new_width, new_height]
        else:
            merged.append(tuple(current))
            current = list(lines[i])    
    merged.append(tuple(current))
    return merged
def recognize_text_accurate(image):
    """Accurate text recognition for individual lines"""
    try:
        if isinstance(image, np.ndarray):
            if len(image.shape) == 2:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            else:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)            
            image_pil = Image.fromarray(image_rgb)
        else:
            image_pil = image       
        # Enhance line image for better recognition
        enhancer = ImageEnhance.Contrast(image_pil)
        image_pil = enhancer.enhance(1.6)       
        enhancer = ImageEnhance.Sharpness(image_pil)
        image_pil = enhancer.enhance(1.3)       
        # Optimal sizing for line images
        target_height = 48
        current_height = image_pil.height       
        if current_height != target_height:
            ratio = target_height / current_height
            new_width = max(32, int(image_pil.width * ratio))
            image_pil = image_pil.resize((new_width, target_height), Image.Resampling.LANCZOS)        
        # Recognition with optimized parameters
        pixel_values = processor(images=image_pil, return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(device)        
        generated_ids = model.generate(
            pixel_values, 
            max_length=128,
            num_beams=5,
            early_stopping=True,
            repetition_penalty=1.5,
            no_repeat_ngram_size=2,
            pad_token_id=processor.tokenizer.pad_token_id
        )       
        text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        text = ' '.join(text.split())  # Normalize whitespace       
        return text       
    except Exception as e:
        print(f"Recognition error: {str(e)}")
        return ""
def create_multi_line_visualization(original, lines, recognized_texts):
    """Create visualization showing all detected lines"""
    viz_img = original.copy()    
    for i, ((y, x, w, h), text) in enumerate(zip(lines, recognized_texts)):
        # Draw bounding box with colors for each line
        colors = [ (255, 0, 0)]
        color = colors[i % len(colors)]       
        cv2.rectangle(viz_img, (x, y), (x + w, y + h), color, 2)       
        # Draw line number
        cv2.putText(viz_img, f"Line {i+1}", (x, y - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 3)        
        # Display recognized text if available
        if text:
            # Simple text display
            text_y = y + h + 20
            if text_y + 15 > viz_img.shape[0]:
                text_y = y - 10           
            display_text = text if len(text) <= 50 else text[:47] + "..."
            cv2.putText(viz_img, display_text, (x, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)   
    return viz_img
def cleanup_old_files():
    """Clean up old files"""
    import time
    current_time = time.time()
    for folder in [UPLOAD_FOLDER, RESULTS_FOLDER, EXPORT_FOLDER]:
        for filename in os.listdir(folder):
            file_path = os.path.join(folder, filename)
            if os.path.isfile(file_path):
                if current_time - os.path.getctime(file_path) > 24 * 3600:
                    os.remove(file_path)          
if __name__ == '__main__':
    print("🚀 Starting Enhanced Multi-Line Detection Server...")
    print("🎯 Focus: Detecting 4+ lines instead of just 1")
    print("🔧 Using: Multiple line detection methods for robustness")
    cleanup_old_files()
    app.run(debug=True, port=8000, host='0.0.0.0')