import cv2
import numpy as np
import time


class AirDrawing:
    def __init__(self):
        self.canvas = None
        self.draw_color = (0, 0, 255)
        self.brush_size = 8
        self.eraser_size = 40
        self.is_drawing = False
        self.last_position = None
        self.history = []
        self.active_tool = 'brush'
        self.last_save_time = 0

    def initialize_canvas(self, frame_shape):
        if self.canvas is None:
            self.canvas = np.zeros(frame_shape, dtype=np.uint8)

    def update_tool(self, gesture_label):
        if gesture_label == 'Thumbs Up':
            self.save_drawing()
        elif gesture_label == 'Open Palm':
            self.active_tool = 'brush'
        elif gesture_label == 'Fist':
            self.active_tool = 'eraser'
        elif gesture_label == 'Victory':
            self.draw_color = (0, 255, 0)
        elif gesture_label == 'Rock Sign':
            self.draw_color = (255, 0, 0)
        elif gesture_label == 'Pointing':
            self.draw_color = (0, 0, 0)

    def draw(self, frame, point):
        self.initialize_canvas(frame.shape)
        if point is None:
            self.last_position = None
            return frame

        if self.active_tool == 'eraser':
            cv2.circle(self.canvas, point, self.eraser_size, (0, 0, 0), -1)
        else:
            if self.last_position is not None:
                cv2.line(self.canvas, self.last_position, point, self.draw_color, self.brush_size)
            cv2.circle(self.canvas, point, self.brush_size // 2, self.draw_color, cv2.FILLED)

        self.last_position = point
        frame = cv2.addWeighted(frame, 0.7, self.canvas, 0.3, 0)
        return frame

    def save_drawing(self):
        now = time.time()
        if now - self.last_save_time < 2:
            return None
        self.last_save_time = now
        if self.canvas is None:
            return None
        filename = f'screenshots/air_drawing_{int(now)}.png'
        cv2.imwrite(filename, self.canvas)
        return filename

    def overlay_status(self, frame):
        cv2.putText(frame, f'Drawing: {self.active_tool}', (20, 70), cv2.FONT_HERSHEY_COMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f'Brush: {self.brush_size}', (20, 100), cv2.FONT_HERSHEY_COMPLEX, 0.7, (255, 255, 255), 2)
        return frame
