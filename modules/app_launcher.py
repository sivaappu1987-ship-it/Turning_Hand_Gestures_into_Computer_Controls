import os
import sys
import webbrowser
import subprocess
import time

from typing import Optional

class AppLauncher:
    def __init__(self):
        self.launch_map = {
            'Victory': self.open_chrome,
            'Open Palm': self.open_file_explorer,
            'Fist': self.open_calculator,
            'Rock Sign': self.open_vs_code,
        }
        self.last_launch_time = 0
        self.cooldown_seconds = 2

    def launch(self, gesture_label: str) -> Optional[str]:
        now = time.time()
        if now - self.last_launch_time < self.cooldown_seconds:
            return None
        action = self.launch_map.get(gesture_label)
        if action:
            self.last_launch_time = now
            try:
                action()
                return gesture_label
            except Exception:
                return None
        return None

    def open_chrome(self):
        if sys.platform.startswith('win'):
            chrome_path = r'C:\Program Files\Google\Chrome\Application\chrome.exe'
            if os.path.exists(chrome_path):
                subprocess.Popen([chrome_path])
                return
        webbrowser.open('https://www.google.com')

    def open_file_explorer(self):
        if sys.platform.startswith('win'):
            os.startfile('explorer')
        elif sys.platform.startswith('darwin'):
            subprocess.Popen(['open', '.'])
        else:
            subprocess.Popen(['xdg-open', '.'])

    def open_calculator(self):
        if sys.platform.startswith('win'):
            subprocess.Popen(['calc.exe'])
        elif sys.platform.startswith('darwin'):
            subprocess.Popen(['open', '-a', 'Calculator'])
        else:
            subprocess.Popen(['gnome-calculator'])

    def open_vs_code(self):
        if sys.platform.startswith('win'):
            subprocess.Popen(['code'])
        else:
            subprocess.Popen(['code'])

    def get_launch_notification(self, gesture_label: str) -> str:
        return f'Launched {gesture_label} action successfully.'
