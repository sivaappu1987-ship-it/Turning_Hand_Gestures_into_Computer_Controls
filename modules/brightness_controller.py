import time
import cv2

try:
    import screen_brightness_control as sbc
except Exception:
    sbc = None


class BrightnessController:
    def __init__(self):
        self.current_brightness = 50
        self._last_change_time = 0
        self._cooldown = 0.4  # seconds between gesture-driven steps
        self._init_brightness()

    def _init_brightness(self):
        if sbc:
            try:
                vals = sbc.get_brightness(display=0)
                if vals:
                    self.current_brightness = int(vals[0])
            except Exception:
                self.current_brightness = 50

    def set_brightness(self, value):
        value = int(max(0, min(100, value)))
        self.current_brightness = value
        if sbc:
            try:
                sbc.set_brightness(value)
            except Exception:
                pass

    def step_brightness(self, direction, step=5):
        """Increase or decrease brightness by step.
        direction: +1 = up, -1 = down.
        Returns True if action was taken.
        """
        now = time.time()
        if now - self._last_change_time < self._cooldown:
            return False
        self._last_change_time = now
        new_val = max(0, min(100, self.current_brightness + direction * step))
        self.set_brightness(new_val)
        return True

    def calculate_brightness_ratio(self, distance, min_dist=25, max_dist=180):
        value = (distance - min_dist) / (max_dist - min_dist)
        return max(0.0, min(1.0, value))

    def draw_brightness_bar(self, frame, percent):
        cv2.rectangle(frame, (90, 150), (120, 400), (255, 255, 255), 2)
        filled = int((percent / 100) * 250)
        cv2.rectangle(frame, (92, 402 - filled), (118, 398), (0, 255, 255), cv2.FILLED)
        cv2.putText(frame, f'Br:{percent}%', (68, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
