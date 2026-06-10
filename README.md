# GestureOS – AI-Powered Gesture Controlled Computer

GestureOS is a futuristic Python-powered human-computer interaction system that enables real-time gesture control using a webcam. The project integrates MediaPipe hand tracking, virtual mouse control, system volume and brightness adjustment, application launching, presentation control, air drawing, AI-based gesture recognition, and optional voice assistant support.

## Features

- Real-time hand detection with MediaPipe
- Smooth virtual mouse movement, clicks, and drag-and-drop
- Volume and brightness control using finger distance gestures
- Application launcher using recognizable hand poses
- PowerPoint slide control with swipe and palm/fist gestures
- Air drawing mode with color selection, eraser, and save support
- AI gesture recognition model training and prediction
- Voice assistant with speech recognition and text-to-speech
- Dashboard overlay showing gesture, confidence, volume, brightness, active app, and FPS

## Folder Structure

```
GestureOS/
├── main.py
├── modules/
│   ├── air_drawing.py
│   ├── app_launcher.py
│   ├── brightness_controller.py
│   ├── gesture_recognizer.py
│   ├── hand_tracking.py
│   ├── mouse_controller.py
│   ├── presentation_controller.py
│   ├── volume_controller.py
│   └── voice_assistant.py
├── ai_model/
│   ├── collect_dataset.py
│   ├── train_model.py
│   └── gesture_model.h5
├── dataset/
├── screenshots/
├── requirements.txt
└── README.md
```

## Installation

1. Create a Python virtual environment:

```bash
python -m venv venv
```

2. Activate the environment:

- Windows:
  ```bash
  venv\Scripts\activate
  ```
- macOS / Linux:
  ```bash
  source venv/bin/activate
  ```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Running GestureOS

```bash
python main.py
```

## Collect Dataset

Use the dataset collection tool to capture gesture images before training the AI model.

```bash
python ai_model/collect_dataset.py
```

## Train the AI Model

```bash
python ai_model/train_model.py
```

## Notes

- The system uses a webcam for tracking hand landmarks.
- Volume control is provided by `pycaw` on Windows.
- Brightness control uses `screen_brightness_control`.
- Voice assistant requires a microphone and internet access for speech recognition.
- The model file will be saved to `ai_model/gesture_model.h5` after training.

## Troubleshooting

- If `pyautogui` does not move the cursor, make sure the script has focus and permissions.
- If brightness changes do not apply, run with administrator privileges.
- If model prediction returns `Unknown`, collect more labeled images and retrain.

## License

This project is designed for educational and demo use in hackathons, portfolios, and research.
