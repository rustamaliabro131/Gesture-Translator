# Hand Gesture Translator

**Developed by Rustam Ali Developer**

A real-time hand gesture recognition and translation system using computer vision, machine learning, and AI. Detects hand shapes, translates them to text, and supports custom gesture training.

## Features

- **Real-time hand tracking** using MediaPipe Hand Landmarker
- **Multi-layered classification** — rule-based, ML (Random Forest), and AI (Google Gemini)
- **40+ built-in gestures** including ASL letters, numbers, and common hand signs
- **Two-hand gesture detection** — prayer, steepling, time-out, and **hand heart** (❤️ → "I Love You!")
- **Dynamic gesture recognition** — waving, pointing, circular motions
- **Custom gesture training** — teach the system new gestures via webcam
- **ML model training** from dataset or webcam recordings
- **Side-panel UI** with live translation display

## Quick Start

### 1. Install Python 3.8+

Download from [python.org](https://www.python.org/downloads/). Make sure to check **"Add Python to PATH"** during installation.

### 2. Download the Project

Clone or download this repository:

```bash
git clone https://github.com/rustamaliabro131/Gesture-Translator.git
cd Gesture-Translator
```

### 3. Install Dependencies

```bash
pip install opencv-python mediapipe numpy google-genai scikit-learn joblib
```

Or use the requirements file:

```bash
pip install -r requirements.txt
```

### 4. (Optional) Configure Google Gemini AI

For AI-powered gesture translation:

1. Get a free API key from [Google AI Studio](https://aistudio.google.com/apikey)
2. Create `config.json` in the project folder:

```json
{
  "gemini_api_key": "YOUR_API_KEY_HERE",
  "enabled": true
}
```

> **Note:** Without a Gemini API key, the system still works using rule-based and ML classification.

### 5. Run the Application

**Windows:**
```bash
double-click run.bat
```

**Or manually:**
```bash
python main.py
```

## Usage

### Basic Controls

| Key | Action |
|-----|--------|
| `Q` or `ESC` | Quit the application |
| `T` | Toggle training mode |
| `SPACE` | Capture gesture sample (in training mode) |

### Supported Gestures

#### Single Hand
- **Thumbs Up** → "Awesome work!"
- **Thumbs Down** → "No way!"
- **Open Palm** → "Hello Everyone!"
- **Fist** → "Stop right there!"
- **Peace Sign** → "Peace and love!"
- **ILoveYou (ILY)** → "I Love You!"
- **Pointing** → "Look over there!"
- **OK Sign** → "All good, no worries!"
- **L Shape** → "L!"
- **Rock On** → "Rock on!"
- And many more (ASL A-Y, numbers, etc.)

#### Two Hands
- **Prayer** (hands together) → "Thank you / Namaste"
- **Steepling** (fingertips touching) → "Thinking..."
- **Time Out** (L + open palm) → "Time out! Stop!"
- **Hand Heart** (both hands in L-shape, thumbs & index tips touching ❤️) → **"I Love You!"**

#### Dynamic Gestures
- **Wave** (open palm moving side-to-side) → "Hey there!"
- **Thank You** (open palm moving down) → "Thanks so much!"
- **Please** (open palm circling) → "Please, I beg you!"
- **Come Here** (pointing + jabbing motion) → "Come here!"

### Training Custom Gestures

1. Press `T` to enter training mode
2. Show your gesture to the camera
3. Press `SPACE` to capture a sample (repeat 3 times)
4. When prompted, enter the label text (e.g., "Hello World!")
5. The gesture is saved and will be recognized in future sessions

## Project Structure

```
Gesture-Translator/
├── main.py                  # Main entry point
├── hand_tracker.py          # MediaPipe hand tracking
├── gesture_classifier.py    # Gesture classification engine
├── ml_classifier.py         # Machine Learning classifier
├── ai_translator.py         # Google Gemini AI integration
├── movement_detector.py     # Dynamic gesture detection
├── trainer.py               # Custom gesture training
├── overlay.py               # UI overlay rendering
├── diagnose.py              # Real-time diagnostic tool
├── extract_features.py      # Dataset feature extraction
├── train_model.py           # ML model training
├── train_webcam.py          # Webcam-based gesture recording
├── process_dataset.py       # Full dataset pipeline
├── hand_landmarker.task     # MediaPipe hand model (7.5 MB)
├── gesture_model/           # Trained ML model
│   ├── model.joblib         # Random Forest model
│   └── metadata.json        # Model metadata
├── gesture_db.json          # Custom gesture database
├── gesture_training_data.npz # Extracted ML features
├── requirements.txt         # Python dependencies
├── run.bat                  # Windows launcher
└── README.md                # This file
```

## Training the ML Model

The project includes a trained ML model (Random Forest) with 98.2% accuracy. To retrain with your own data:

### From Webcam
```bash
python train_webcam.py
```
Record 80+ samples for each gesture.

### From the LeapGestRecog Dataset
Place the LeapGestRecog dataset in the project folder, then:
```bash
python process_dataset.py
```

## Requirements

- Python 3.8+
- Webcam
- 4 GB RAM (8 GB recommended)
- Windows / macOS / Linux

Dependencies: opencv-python, mediapipe, numpy, google-genai (optional), scikit-learn, joblib

## License

This project is open source. Feel free to use, modify, and share.

---

**Created with ❤️ by Rustam Ali Developer**
