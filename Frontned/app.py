# app.py (with error handling)
from flask import Flask, render_template, Response, jsonify, request, session, redirect, url_for, send_file
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
import cv2
import numpy as np
from ultralytics import YOLO
from tensorflow.keras.models import load_model
import os
import threading
import time
from queue import Queue
import random
import glob
from datetime import datetime
import json
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = 'your-secret-key-here-change-in-production'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['PERMANENT_SESSION_LIFETIME'] = 1800

db = SQLAlchemy(app)

# Model paths
FACE_MODEL_PATH = "Models/best.pt"
EMOTION_MODEL_PATH = "Models/vgg16_emotion_model.keras"

# Check if models exist
if not os.path.exists(FACE_MODEL_PATH):
    print(f"ERROR: Face model not found at {FACE_MODEL_PATH}")
    exit(1)
if not os.path.exists(EMOTION_MODEL_PATH):
    print(f"ERROR: Emotion model not found at {EMOTION_MODEL_PATH}")
    exit(1)

# Load models
print("Loading models...")
try:
    face_model = YOLO(FACE_MODEL_PATH)
    emotion_model = load_model(EMOTION_MODEL_PATH)
    print("Models loaded successfully!")
except Exception as e:
    print(f"ERROR loading models: {e}")
    exit(1)

# Emotion label mapping
emotion_labels = {
    0: 'anger',
    1: 'normal',
    2: 'disgust',
    3: 'fear',
    4: 'happy',
    5: 'sadness',
    6: 'surprise'
}

# Music therapy mapping
MUSIC_FOLDERS = {
    'anger': 'static/music/calming/',
    'normal': 'static/music/relaxing/',
    'disgust': 'static/music/calming/',
    'fear': 'static/music/soothing/',
    'happy': 'static/music/energetic/',
    'sadness': 'static/music/comforting/',
    'surprise': 'static/music/inspirational/'
}

# Create music folders if they don't exist
for folder in MUSIC_FOLDERS.values():
    os.makedirs(folder, exist_ok=True)

# User Model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(200), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

with app.app_context():
    db.create_all()

# Session data storage
session_data_map = {}
session_map_lock = threading.Lock()

class SessionData:
    def __init__(self, session_id):
        self.session_id = session_id
        self.latest_frame = None
        self.latest_detections = []
        self.current_detections = []
        self.camera_running = False
        self.current_emotion = None
        self.current_music = None
        self.frame_lock = threading.Lock()
        self.detection_lock = threading.Lock()
        self.cap = None
        self.camera_index = 0
        self.camera_initialized = False
        self.last_detection_time = 0
        self.detection_interval = 0.3
        self.detection_thread = None
        self.stop_detection = False

def get_session_data(session_id=None):
    if session_id is None:
        session_id = session.get('session_id')
    
    if not session_id:
        session_id = str(time.time()) + str(random.randint(1000, 9999))
        session['session_id'] = session_id
    
    with session_map_lock:
        if session_id not in session_data_map:
            session_data_map[session_id] = SessionData(session_id)
            logger.info(f"Created new session data: {session_id[:8]}")
    
    return session_data_map[session_id]

def cleanup_session_data(session_id):
    with session_map_lock:
        if session_id in session_data_map:
            data = session_data_map[session_id]
            data.camera_running = False
            data.stop_detection = True
            
            if data.detection_thread and data.detection_thread.is_alive():
                data.detection_thread.join(timeout=1)
            
            if data.cap and hasattr(data.cap, 'isOpened') and data.cap.isOpened():
                data.cap.release()
                data.cap = None
            
            del session_data_map[session_id]

def preprocess_for_emotion(face_img, target_size=64):
    if face_img.size == 0:
        return None
    
    try:
        img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (target_size, target_size))
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        return img
    except Exception as e:
        logger.error(f"Error preprocessing face: {e}")
        return None

def get_random_music(emotion):
    folder = MUSIC_FOLDERS.get(emotion, 'static/music/relaxing/')
    
    music_files = []
    for ext in ['*.mp3', '*.wav', '*.m4a', '*.flac', '*.ogg']:
        music_files.extend(glob.glob(os.path.join(folder, ext)))
    
    for file in os.listdir(folder):
        if file.endswith(('.mp3', '.wav', '.m4a', '.flac', '.ogg')):
            music_files.append(os.path.join(folder, file))
    
    if not music_files:
        # Fallback
        for fallback_folder in MUSIC_FOLDERS.values():
            for ext in ['*.mp3', '*.wav']:
                music_files.extend(glob.glob(os.path.join(fallback_folder, ext)))
    
    if not music_files:
        return None
    
    return random.choice(music_files)

def process_detection(session_data_obj):
    """Continuous detection thread"""
    logger.info(f"Starting detection thread for session {session_data_obj.session_id[:8]}")
    
    while not session_data_obj.stop_detection and session_data_obj.camera_running:
        try:
            # Check if enough time has passed since last detection
            current_time = time.time()
            if current_time - session_data_obj.last_detection_time < session_data_obj.detection_interval:
                time.sleep(0.01)
                continue
            
            # Get the latest frame
            frame = None
            with session_data_obj.frame_lock:
                if session_data_obj.latest_frame is not None:
                    frame = session_data_obj.latest_frame.copy()
            
            if frame is None:
                time.sleep(0.01)
                continue
            
            # Resize for faster processing
            small_frame = cv2.resize(frame, (320, 240))
            
            # Detect faces with YOLO
            results = face_model.predict(
                source=small_frame,
                imgsz=320,
                conf=0.25,
                iou=0.45,
                verbose=False,
                max_det=10
            )
            
            detections = []
            
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                
                for i, box in enumerate(boxes):
                    try:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        
                        # Scale coordinates back to original frame size
                        scale_x = frame.shape[1] / small_frame.shape[1]
                        scale_y = frame.shape[0] / small_frame.shape[0]
                        
                        x1 = int(x1 * scale_x)
                        y1 = int(y1 * scale_y)
                        x2 = int(x2 * scale_x)
                        y2 = int(y2 * scale_y)
                        conf = float(box.conf[0])
                        
                        # Ensure valid bounding box
                        if x2 <= x1 or y2 <= y1:
                            continue
                        
                        # Crop face
                        face_crop = frame[max(0, y1):min(frame.shape[0], y2), 
                                         max(0, x1):min(frame.shape[1], x2)]
                        
                        if face_crop.size == 0:
                            continue
                        
                        # Predict emotion
                        emotion = "unknown"
                        emotion_conf = 0.0
                        
                        try:
                            processed = preprocess_for_emotion(face_crop)
                            if processed is not None:
                                pred = emotion_model.predict(processed, verbose=0)
                                pred_class = np.argmax(pred, axis=1)[0]
                                emotion_conf = float(pred[0][pred_class])
                                emotion = emotion_labels.get(pred_class, "unknown")
                        except Exception as e:
                            logger.error(f"Emotion prediction error: {e}")
                        
                        detections.append({
                            'bbox': [x1, y1, x2, y2],
                            'confidence': conf,
                            'emotion': emotion,
                            'emotion_confidence': emotion_conf,
                            'timestamp': current_time
                        })
                    except Exception as e:
                        logger.error(f"Error processing box: {e}")
                        continue
            
            # Update detections
            with session_data_obj.detection_lock:
                if detections:
                    session_data_obj.latest_detections = detections
                    session_data_obj.current_detections = detections.copy()
                    
                    # Update current emotion from the most confident detection
                    if detections:
                        best_detection = max(detections, key=lambda x: x['emotion_confidence'])
                        if best_detection['emotion'] != 'unknown' and best_detection['emotion_confidence'] > 0.6:
                            session_data_obj.current_emotion = best_detection['emotion']
                else:
                    # Keep old detections for a short time to prevent blinking
                    if current_time - session_data_obj.last_detection_time > 1.0:
                        session_data_obj.latest_detections = []
                        session_data_obj.current_detections = []
            
            session_data_obj.last_detection_time = current_time
            
            time.sleep(0.01)
            
        except Exception as e:
            logger.error(f"Detection processing error: {e}")
            time.sleep(0.1)
            continue
    
    logger.info(f"Detection thread stopped for session {session_data_obj.session_id[:8]}")

def generate_frames(session_id=None):
    """Generate video frames for streaming"""
    session_data_obj = get_session_data(session_id)
    
    # Color map for different emotions
    color_map = {
        'happy': (0, 255, 0),
        'anger': (0, 0, 255),
        'sadness': (255, 0, 0),
        'surprise': (0, 255, 255),
        'fear': (255, 0, 255),
        'disgust': (0, 165, 255),
        'normal': (255, 255, 0)
    }
    
    while True:
        try:
            frame = None
            
            if session_data_obj.camera_running and session_data_obj.camera_initialized:
                try:
                    ret, frame = session_data_obj.cap.read()
                    if not ret:
                        # Create error frame
                        frame = np.zeros((480, 640, 3), dtype=np.uint8)
                        cv2.putText(frame, "Camera Error", (200, 240),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    else:
                        # Store latest frame for detection thread
                        with session_data_obj.frame_lock:
                            session_data_obj.latest_frame = frame.copy()
                        
                        # Resize if needed
                        if frame.shape[1] > 640 or frame.shape[0] > 480:
                            frame = cv2.resize(frame, (640, 480))
                        
                        # Draw current detections
                        with session_data_obj.detection_lock:
                            detections = session_data_obj.current_detections.copy()
                        
                        if detections:
                            for det in detections:
                                try:
                                    x1, y1, x2, y2 = det['bbox']
                                    emotion = det['emotion']
                                    emo_conf = det['emotion_confidence']
                                    
                                    color = color_map.get(emotion, (0, 165, 255))
                                    
                                    # Draw bounding box
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                                    
                                    # Draw label background
                                    label = f"{emotion} ({emo_conf:.2f})"
                                    text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                                    cv2.rectangle(frame, 
                                                (x1, y1 - text_size[1] - 10), 
                                                (x1 + text_size[0], y1), 
                                                color, -1)
                                    
                                    # Draw label text
                                    cv2.putText(frame, label, (x1, y1 - 5),
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                                except Exception as e:
                                    logger.error(f"Error drawing detection: {e}")
                                    continue
                        
                        # Add status text
                        cv2.putText(frame, f"Faces: {len(detections)}", (10, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        if session_data_obj.current_emotion:
                            cv2.putText(frame, f"Emotion: {session_data_obj.current_emotion}", (10, 60),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                except Exception as e:
                    logger.error(f"Camera read error: {e}")
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    cv2.putText(frame, "Camera Error", (200, 240),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                # Create waiting frame
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(frame, "Click 'Start Detection'", (180, 240),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Encode frame to JPEG
            try:
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                else:
                    # Send black frame
                    black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                    ret, buffer = cv2.imencode('.jpg', black_frame)
                    if ret:
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            except Exception as e:
                logger.error(f"Error encoding frame: {e}")
                black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
                ret, buffer = cv2.imencode('.jpg', black_frame)
                if ret:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            
            # Control frame rate
            time.sleep(0.033)
            
        except Exception as e:
            logger.error(f"Error in generate_frames: {e}")
            time.sleep(0.1)

def start_camera_for_session(session_id):
    """Start camera and detection thread"""
    try:
        session_data_obj = get_session_data(session_id)
        
        if session_data_obj.camera_running:
            logger.info(f"Camera already running for session {session_data_obj.session_id[:8]}")
            return True, "Camera already running"
        
        logger.info(f"Starting camera for session {session_data_obj.session_id[:8]}")
        
        # Reset session data
        with session_data_obj.detection_lock:
            session_data_obj.latest_detections = []
            session_data_obj.current_detections = []
            session_data_obj.current_emotion = None
        
        session_data_obj.camera_running = True
        session_data_obj.stop_detection = False
        session_data_obj.camera_initialized = False
        
        # Try to open camera
        try:
            session_data_obj.cap = cv2.VideoCapture(0)  # Use default camera
            
            if not session_data_obj.cap.isOpened():
                # Try alternative indices
                for i in range(1, 3):
                    session_data_obj.cap = cv2.VideoCapture(i)
                    if session_data_obj.cap.isOpened():
                        session_data_obj.camera_index = i
                        break
            
            if session_data_obj.cap.isOpened():
                # Set camera properties
                session_data_obj.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                session_data_obj.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                session_data_obj.cap.set(cv2.CAP_PROP_FPS, 30)
                
                # Warm up camera
                for _ in range(5):
                    ret, _ = session_data_obj.cap.read()
                
                session_data_obj.camera_initialized = True
                logger.info(f"Camera started successfully")
                
                # Start detection thread
                session_data_obj.detection_thread = threading.Thread(
                    target=process_detection,
                    args=(session_data_obj,),
                    daemon=True
                )
                session_data_obj.detection_thread.start()
                
                return True, "Camera started successfully"
            else:
                logger.error("Could not open any camera")
                session_data_obj.camera_running = False
                return False, "Could not open any camera. Please check if camera is connected."
                
        except Exception as e:
            logger.error(f"Error starting camera: {e}")
            session_data_obj.camera_running = False
            return False, f"Error starting camera: {str(e)}"
            
    except Exception as e:
        logger.error(f"Error in start_camera_for_session: {e}")
        return False, f"Server error: {str(e)}"

def stop_camera_for_session(session_id):
    """Stop camera and detection thread"""
    try:
        session_data_obj = get_session_data(session_id)
        
        if not session_data_obj.camera_running:
            return True, "Camera already stopped"
        
        logger.info(f"Stopping camera for session {session_data_obj.session_id[:8]}")
        session_data_obj.camera_running = False
        session_data_obj.stop_detection = True
        
        # Wait for detection thread
        if session_data_obj.detection_thread and session_data_obj.detection_thread.is_alive():
            session_data_obj.detection_thread.join(timeout=1)
        
        # Release camera
        if session_data_obj.cap and hasattr(session_data_obj.cap, 'isOpened') and session_data_obj.cap.isOpened():
            session_data_obj.cap.release()
        
        session_data_obj.cap = None
        session_data_obj.camera_initialized = False
        
        # Clear data
        with session_data_obj.detection_lock:
            session_data_obj.latest_detections = []
            session_data_obj.current_detections = []
            session_data_obj.current_emotion = None
        
        with session_data_obj.frame_lock:
            session_data_obj.latest_frame = None
        
        return True, "Camera stopped successfully"
        
    except Exception as e:
        logger.error(f"Error in stop_camera_for_session: {e}")
        return False, f"Server error: {str(e)}"

# ROUTES

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    if 'session_id' not in session:
        session['session_id'] = str(time.time()) + str(random.randint(1000, 9999))
    
    get_session_data(session['session_id'])
    session.permanent = True
    
    return render_template('dashboard.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = User.query.filter_by(username=username).first()
        
        if user and check_password_hash(user.password_hash, password):
            session['user_id'] = user.id
            session['username'] = user.username
            session.permanent = True
            session['session_id'] = str(time.time()) + str(random.randint(1000, 9999))
            
            return jsonify({'success': True, 'message': 'Login successful!'})
        
        return jsonify({'success': False, 'message': 'Invalid credentials!'})
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        if User.query.filter_by(username=username).first():
            return jsonify({'success': False, 'message': 'Username already exists!'})
        
        if User.query.filter_by(email=email).first():
            return jsonify({'success': False, 'message': 'Email already registered!'})
        
        hashed_password = generate_password_hash(password)
        new_user = User(username=username, email=email, password_hash=hashed_password)
        
        try:
            db.session.add(new_user)
            db.session.commit()
            return jsonify({'success': True, 'message': 'Registration successful!'})
        except:
            return jsonify({'success': False, 'message': 'Registration failed!'})
    
    return render_template('register.html')

@app.route('/logout')
def logout():
    session_id = session.get('session_id')
    if session_id:
        cleanup_session_data(session_id)
    
    session.clear()
    return redirect(url_for('home'))

@app.route('/video_feed')
def video_feed():
    """Video streaming route."""
    try:
        session_id = session.get('session_id')
        return Response(generate_frames(session_id),
                        mimetype='multipart/x-mixed-replace; boundary=frame')
    except Exception as e:
        logger.error(f"Error in video_feed: {e}")
        # Return a simple error response
        def error_frames():
            while True:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(frame, "Video Feed Error", (180, 240),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                ret, buffer = cv2.imencode('.jpg', frame)
                if ret:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                time.sleep(1)
        
        return Response(error_frames(),
                        mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_camera', methods=['POST'])
def api_start_camera():
    try:
        session_id = session.get('session_id')
        if not session_id:
            return jsonify({'status': 'error', 'message': 'No session found. Please refresh the page.'})
        
        success, message = start_camera_for_session(session_id)
        
        if success:
            return jsonify({'status': 'success', 'message': message})
        else:
            return jsonify({'status': 'error', 'message': message})
            
    except Exception as e:
        logger.error(f"Error in api_start_camera: {e}")
        return jsonify({'status': 'error', 'message': f'Server error: {str(e)}'})

@app.route('/stop_camera', methods=['POST'])
def api_stop_camera():
    try:
        session_id = session.get('session_id')
        if not session_id:
            return jsonify({'status': 'error', 'message': 'No session found'})
        
        success, message = stop_camera_for_session(session_id)
        
        if success:
            return jsonify({'status': 'success', 'message': message})
        else:
            return jsonify({'status': 'error', 'message': message})
            
    except Exception as e:
        logger.error(f"Error in api_stop_camera: {e}")
        return jsonify({'status': 'error', 'message': f'Server error: {str(e)}'})

@app.route('/get_detections', methods=['GET'])
def get_detections():
    try:
        session_id = session.get('session_id')
        if not session_id:
            return jsonify({'error': 'No session', 'faces': [], 'count': 0, 'current_emotion': None}), 200
        
        session_data_obj = get_session_data(session_id)
        
        with session_data_obj.detection_lock:
            detections = session_data_obj.current_detections.copy()
        
        return jsonify({
            'faces': detections,
            'count': len(detections),
            'current_emotion': session_data_obj.current_emotion,
            'camera_running': session_data_obj.camera_running,
            'camera_initialized': session_data_obj.camera_initialized
        })
        
    except Exception as e:
        logger.error(f"Error in get_detections: {e}")
        return jsonify({'error': str(e), 'faces': [], 'count': 0, 'current_emotion': None}), 200

@app.route('/get_music', methods=['POST'])
def get_music():
    try:
        if 'user_id' not in session:
            return jsonify({'error': 'Not authenticated'}), 401
        
        session_id = session.get('session_id')
        if not session_id:
            return jsonify({'error': 'No session'}), 400
        
        session_data_obj = get_session_data(session_id)
        
        data = request.json
        emotion = data.get('emotion', session_data_obj.current_emotion or 'normal')
        
        music_path = get_random_music(emotion)
        
        if not music_path:
            return jsonify({'success': False, 'message': 'No music files found for this emotion'})
        
        session_data_obj.current_music = music_path
        
        # Return relative path for web access
        if music_path.startswith('static/'):
            web_path = music_path
        else:
            web_path = '/' + music_path
        
        return jsonify({
            'success': True,
            'music_path': web_path,
            'music_name': os.path.basename(music_path),
            'emotion': emotion
        })
        
    except Exception as e:
        logger.error(f"Error in get_music: {e}")
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/play_music/<path:filename>')
def play_music(filename):
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    filename = filename.split('?')[0]
    
    for folder in MUSIC_FOLDERS.values():
        filepath = os.path.join(folder, filename)
        if os.path.exists(filepath):
            return send_file(filepath, mimetype='audio/mpeg')
    
    return '', 204

@app.route('/get_status', methods=['GET'])
def get_status():
    try:
        session_id = session.get('session_id')
        if not session_id:
            return jsonify({
                'camera_running': False,
                'camera_initialized': False,
                'current_emotion': None,
                'session_id': 'none'
            })
        
        session_data_obj = get_session_data(session_id)
        
        return jsonify({
            'camera_running': session_data_obj.camera_running,
            'camera_initialized': session_data_obj.camera_initialized,
            'current_emotion': session_data_obj.current_emotion,
            'session_id': session_id
        })
        
    except Exception as e:
        logger.error(f"Error in get_status: {e}")
        return jsonify({
            'camera_running': False,
            'camera_initialized': False,
            'current_emotion': None,
            'session_id': 'error'
        })

if __name__ == '__main__':
    # Create necessary directories
    os.makedirs('static/music', exist_ok=True)
    for folder in MUSIC_FOLDERS.values():
        os.makedirs(folder, exist_ok=True)
    
    print("=" * 60)
    print("Starting AI Music Therapy Application...")
    print("=" * 60)
    print(f"Face Model: {FACE_MODEL_PATH}")
    print(f"Emotion Model: {EMOTION_MODEL_PATH}")
    print("Server running at http://localhost:5000")
    print("Dashboard: http://localhost:5000/dashboard")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True, use_reloader=False)