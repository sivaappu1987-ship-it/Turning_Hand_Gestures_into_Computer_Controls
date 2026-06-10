import keyboard


class PresentationController:
    def __init__(self):
        self.current_mode = 'inactive'

    def next_slide(self):
        keyboard.press_and_release('right')
        self.current_mode = 'presentation'

    def previous_slide(self):
        keyboard.press_and_release('left')
        self.current_mode = 'presentation'

    def start_presentation(self):
        keyboard.press_and_release('f5')
        self.current_mode = 'presentation'

    def exit_presentation(self):
        keyboard.press_and_release('esc')
        self.current_mode = 'inactive'
