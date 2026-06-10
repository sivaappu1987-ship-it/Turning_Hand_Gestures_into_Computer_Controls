import math
import time

try:
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    import comtypes
    from ctypes import cast, POINTER
    from comtypes import CLSCTX_ALL
except Exception:
    AudioUtilities = None
    IAudioEndpointVolume = None
    cast = None
    POINTER = None
    CLSCTX_ALL = None

import cv2


class VolumeController:
    def __init__(self):
        self.volume_range = (0.0, 1.0)
        self.current_volume = 0.5
        self.volume = None
        self._init_audio_interface()
        self._last_change_time = 0
        self._cooldown = 0.5  # seconds between thumbs-up/down volume steps

    def _init_audio_interface(self):
        if AudioUtilities and IAudioEndpointVolume:
            try:
                devices = AudioUtilities.GetSpeakers()
                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                self.volume = cast(interface, POINTER(IAudioEndpointVolume))
                self.volume_range = self.volume.GetVolumeRange()[:2]
                # Sync current_volume with system
                self.current_volume = self.volume.GetMasterVolumeLevelScalar()
            except Exception:
                self.volume = None

    def set_volume(self, ratio):
        ratio = max(0.0, min(1.0, ratio))
        self.current_volume = ratio
        if self.volume:
            try:
                self.volume.SetMasterVolumeLevelScalar(ratio, None)
            except Exception:
                pass

    def step_volume(self, direction, step=0.05):
        """Increase or decrease volume by a fixed step.
        direction: +1 = up, -1 = down
        Returns True if action was taken (respects cooldown).
        """
        now = time.time()
        if now - self._last_change_time < self._cooldown:
            return False
        self._last_change_time = now
        new_vol = max(0.0, min(1.0, self.current_volume + direction * step))
        self.set_volume(new_vol)
        return True

    def get_volume_percentage(self):
        return int(self.current_volume * 100)

    def calculate_volume_ratio(self, distance, min_dist=15, max_dist=180):
        value = (distance - min_dist) / (max_dist - min_dist)
        return max(0.0, min(1.0, value))

    def draw_volume_bar(self, frame, percent):
        cv2.rectangle(frame, (30, 150), (60, 400), (255, 255, 255), 2)
        filled = int((percent / 100) * 250)
        cv2.rectangle(frame, (32, 402 - filled), (58, 398), (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, f'Vol:{percent}%', (5, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
