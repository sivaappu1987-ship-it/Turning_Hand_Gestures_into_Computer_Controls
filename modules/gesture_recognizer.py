import os
import cv2
import numpy as np
try:
    from tensorflow.keras.models import load_model
except ImportError:
    try:
        from keras.models import load_model
    except ImportError:
        from keras._tf_keras.keras.models import load_model



class GestureRecognizer:
    def __init__(self, model_path='ai_model/gesture_model.h5'):
        self.model_path = model_path
        self.model = None
        self.gesture_classes = [
            'Open Palm',
            'Fist',
            'Victory',
            'Thumbs Up',
            'Thumbs Down',
            'Rock Sign',
            'Pointing',
            'Okay Sign',
        ]
        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_path):
            try:
                self.model = load_model(self.model_path)
            except Exception:
                self.model = None
        else:
            self.model = None

    def predict(self, frame, hand):
        if self.model is None or hand is None:
            return 'Unknown', 0.0
        x_min, y_min, x_max, y_max = hand['bbox']
        h, w, _ = frame.shape
        x1, y1 = max(0, x_min - 20), max(0, y_min - 20)
        x2, y2 = min(w, x_max + 20), min(h, y_max + 20)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return 'Unknown', 0.0
        image = cv2.resize(crop, (128, 128))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype('float32') / 255.0
        image = np.expand_dims(image, axis=0)
        preds = self.model.predict(image)
        index = int(np.argmax(preds[0]))
        confidence = float(np.max(preds[0]))
        label = self.gesture_classes[index] if index < len(self.gesture_classes) else 'Unknown'
        return label, confidence
