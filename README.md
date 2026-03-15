# Facial-Expression-Driven-Music-Therapy-using-Deep-Learning
A real-time facial emotion detection system that combines deep learning models with adaptive music therapy. Uses YOLOv12 for face detection and VGG16 for emotion classification to recommend therapeutic music based on detected emotions.

## Features

✨ **Real-time Face Detection** - YOLOv12 based facial detection with high accuracy  
😊 **Emotion Recognition** - VGG16 deep learning model classifies 7 emotions  
🎵 **Adaptive Music Therapy** - Automatically selects therapeutic music based on detected emotions  
📊 **Live Dashboard** - Real-time visualization with statistics and metrics  
🔐 **User Authentication** - Secure login/registration system  
🎥 **Multi-session Support** - Handle multiple concurrent users  
📁 **Image Upload Analysis** - Analyze uploaded photos for emotion detection  

## Supported Emotions

- 😠 **Anger** → Calming Music
- 😐 **Normal** → Relaxing Music
- 🤢 **Disgust** → Calming Music
- 😨 **Fear** → Soothing Music
- 😊 **Happy** → Energetic Music
- 😢 **Sadness** → Comforting Music
- 😲 **Surprise** → Inspirational Music

## System Architecture

```
┌─────────────────────────────────────────────┐
│         Web Browser / Frontend              │
│    (Dashboard.html / Index_old.html)        │
└──────────────────┬──────────────────────────┘
                   │ HTTP/WebSocket
┌──────────────────┴──────────────────────────┐
│      Flask Web Server (app.py)              │
├──────────────────────────────────────────────┤
│  • Session Management                        │
│  • Video Stream Handler                      │
│  • API Endpoints                             │
│  • Authentication                            │
└──────────────────┬──────────────────────────┘
                   │
        ┌──────────┴──────────┐
        │                     │
    ┌───▼────┐          ┌──────▼────┐
    │ YOLOv8 │          │  VGG16    │
    │  Face  │          │ Emotion   │
    │Detector│          │ Model     │
    └────────┘          └───────────┘
```

## Prerequisites

### System Requirements
- **Python** 3.10.18
- **GPU** (NVIDIA CUDA recommended for faster inference)
- **Webcam** (for real-time detection)
- **OS**: Windows 10+, macOS, or Linux

### Required Libraries

```bash
Flask==2.3.0
Flask-SQLAlchemy==3.0.0
OpenCV-Python==4.6.0
NumPy==1.24.0
TensorFlow==2.12.0
Keras==2.12.0
ultralytics==8.0.0
Werkzeug==2.3.0
```

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/dayavallepu/Facial-Expression-Driven-Music-Therapy-using-Deep-Learning.git
cd "Facial Expression-Driven Music Therapy"
```

### 2. Create Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download Pre-trained Models

Place your trained models in the `Models/` directory:

```
Models/
├── best.pt                          # YOLOv8 Face Detection Model
└── vgg16_emotion_model.keras        # VGG16 Emotion Classification Model
```

### 5. Organize Music Library

Create the following directory structure and add MP3 files:

```
static/music/
├── anger/               # Calming music tracks
├── normal/              # Relaxing music tracks
├── disgust/             # Calming music tracks
├── fear/                # Soothing music tracks
├── happy/               # Energetic music tracks
├── sadness/             # Comforting music tracks
└── surprise/            # Inspirational music tracks
```

## Quick Start

### Option 1: Using app.py (Advanced Features)

```bash
python app.py
```

Then open your browser:
- **Dashboard**: http://localhost:5000/dashboard
- **Home**: http://localhost:5000/



Then open your browser:
- **Main Page**: http://localhost:5000/

### Access the Application

1. Open `http://localhost:5000` in your web browser
2. Create an account or login
3. Click "Start Camera" or "Start Detection"
4. Watch real-time facial emotion detection
5. Music recommendations will play automatically

## API Endpoints

### Video & Camera
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/video_feed` | GET | Stream live video with detections |
| `/test_video_feed` | GET | Test video feed (pattern-based) |
| `/start_camera` | POST | Start camera capture |
| `/stop_camera` | POST | Stop camera capture |
| `/test_camera` | GET | Test camera availability |

### Status & Info
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/get_status` | GET | Get system status |
| `/get_detections` | GET | Get latest detections |
| `/get_fps` | GET | Get FPS metrics |
| `/debug_info` | GET | Get debug information |

### User Management
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/register` | POST | Register new user |
| `/login` | POST | Login user |
| `/logout` | GET | Logout user |

### Image Processing
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/process_image` | POST | Analyze uploaded image |

## Configuration

### app.py Settings

Edit the top of `app.py` to customize:

```python
# Model paths
FACE_MODEL_PATH = "Models/best.pt"
EMOTION_MODEL_PATH = "Models/vgg16_emotion_model.keras"

# Flask settings
app.secret_key = 'your-secret-key-here-change-in-production'

# Session timeout (seconds)
PERMANENT_SESSION_LIFETIME = 1800  # 30 minutes

# Music therapy mapping
MUSIC_FOLDERS = {
    'anger': 'static/music/calming/',
    'normal': 'static/music/relaxing/',
    # ... etc
}
```

### Camera Settings

```python
# Video capture properties
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 30
BUFFER_SIZE = 1  # Minimize latency
```

## Project Structure

```
Facial Expression-Driven Music Therapy/
├── app.py                      # Main Flask application (advanced)
├── app2.py                     # Alternative Flask app (simplified)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── Models/
│   ├── best.pt                # YOLOv8 face detection model
│   └── vgg16_emotion_model.keras # VGG16 emotion model
│
├── static/
│   ├── music/
│   │   ├── anger/             # Calming tracks
│   │   ├── normal/            # Relaxing tracks
│   │   ├── disgust/           # Calming tracks
│   │   ├── fear/              # Soothing tracks
│   │   ├── happy/             # Energetic tracks
│   │   ├── sadness/           # Comforting tracks
│   │   └── surprise/          # Inspirational tracks
│   └── (other static assets)
│
├── templates/
│   ├── dashboard.html         # Advanced dashboard (app.py)
│   ├── home.html              # Home page
│   ├── login.html             # Login page
│   ├── register.html          # Registration page
│   └── index_old.html         # Simple interface (app2.py)
│
├── instance/
│   └── users.db               # SQLite database
│
└── __pycache__/               # Python cache (auto-generated)
```

## Usage Guide

### For App.py (Dashboard Version)

1. **Register/Login**
   - Create account on `/register` or login on `/login`
   - Secure password hashing with Werkzeug

2. **Access Dashboard**
   - Go to http://localhost:5000/dashboard
   - Real-time video feed with emotion overlays
   - Live statistics and detection history

3. **Start Detection**
   - Click "Start Detection" button
   - System initializes camera and processing threads
   - Music plays automatically based on detected emotion

4. **Stop Session**
   - Click "Stop" to end detection
   - Session data is cleaned up

### For App2.py (Simple Version)

1. **Access Main Page**
   - Go to http://localhost:5000
   - Simple, responsive interface

2. **Test Camera**
   - Click "Test Camera" to verify webcam
   - Shows available cameras and resolution

3. **Start Detection**
   - Click "Start Camera"
   - View live feed with detections
   - Upload images for offline analysis

## Troubleshooting

### Camera Not Opening

**Issue**: "No camera detected" or camera test fails

**Solutions**:
1. **Check Device Manager** - Camera should appear under "Imaging devices"
2. **Close Other Apps** - Skype, Zoom, Discord may lock the camera
3. **Try Different Ports** - USB 2.0 vs 3.0
4. **Restart Application** - Full restart often helps
5. **Reinstall Camera Drivers** - Update from manufacturer

### Models Not Loading

**Issue**: "ERROR: Model not found" or import errors

**Solutions**:
1. **Verify Model Paths**: Check `Models/best.pt` and `Models/vgg16_emotion_model.keras` exist
2. **Install TensorFlow**: `pip install tensorflow>=2.12.0`
3. **Install PyTorch**: `pip install torch torchvision -f https://download.pytorch.org/whl/torch_stable.html`
4. **Check Python Version**: Use Python 3.8+

### Slow Performance

**Issue**: Low FPS, laggy video

**Solutions**:
1. **Use GPU** - Install CUDA for faster inference
2. **Reduce Frame Size** - Lower resolution = faster processing
3. **Skip Frames** - Process every 3rd or 5th frame
4. **Close Background Apps** - Free up system resources
5. **Use app2.py** - Simpler, more optimized version

### Database Issues

**Issue**: "No such table: user" or database errors

**Solutions**:
```bash
# Delete old database and restart
rm instance/users.db
python app.py
```

## Performance Tips

1. **GPU Acceleration**
   - Use NVIDIA GPU with CUDA for 10x faster inference
   - Install: `pip install tensorflow-gpu`

2. **Frame Skipping**
   - Process every 3-5 frames instead of all frames
   - Reduces latency while maintaining accuracy

3. **Model Optimization**
   - Use model quantization for smaller models
   - Convert to TensorFlow Lite for edge devices

4. **Threading**
   - Separate threads for capture, processing, and streaming
   - Prevents UI blocking

## Model Information

### YOLOv8 Face Detection
- **Input Size**: 320-640 pixels
- **Output**: Bounding boxes + confidence scores
- **Speed**: ~30-100 FPS (depends on hardware)
- **Accuracy**: 95%+ detection rate

### VGG16 Emotion Classification
- **Input Size**: 64×64×3 (RGB)
- **Classes**: 7 emotions
- **Output**: Emotion class + confidence
- **Speed**: ~50-200 FPS (depends on hardware)

## Security Considerations

⚠️ **Important Security Notes**:

1. **Change Secret Key** in production:
   ```python
   app.secret_key = 'generate-secure-random-string'
   ```

2. **Use HTTPS** in production - install SSL certificate

3. **Database Security**:
   - Passwords are hashed with Werkzeug
   - Use strong database passwords

4. **API Security**:
   - Add rate limiting for sensitive endpoints
   - Validate all user inputs
   - Use CSRF tokens

5. **Model Security**:
   - Verify model file integrity
   - Keep models up to date

## Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/emotion-enhancement`)
3. Commit changes (`git commit -m 'Add new emotion detection'`)
4. Push to branch (`git push origin feature/emotion-enhancement`)
5. Open Pull Request



## Authors

**Developer**: Dhayakar.V 
**Project**: Facial Expression-Driven Music Therapy  
**Date**: 2026

## Acknowledgments

- 🙏 YOLOv12 by Ultralytics
- 🙏 VGG16 by Visual Geometry Group
- 🙏 Flask community for the excellent web framework
- 🙏 OpenCV for computer vision tools
- 🙏 TensorFlow/Keras for deep learning




### Version 1.0.0 (2026-01-12)
- ✅ Initial release
- ✅ Real-time face detection with YOLOv8
- ✅ Emotion classification with VGG16
- ✅ Adaptive music therapy system
- ✅ User authentication system
- ✅ Multi-session support
- ✅ Web dashboard
- ✅ Image upload analysis

---

**Happy Detecting! 🎉** Let music heal emotions through the power of AI. 🎵😊
