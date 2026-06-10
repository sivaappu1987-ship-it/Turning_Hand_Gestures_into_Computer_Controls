import speech_recognition as sr
import pyttsx3
import webbrowser
import subprocess
import sys


class VoiceAssistant:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.engine = pyttsx3.init()
        self.commands = {
            'open chrome': self.open_chrome,
            'open youtube': self.open_youtube,
            'search python': self.search_python,
            'close application': self.close_application,
        }

    def speak(self, message: str):
        self.engine.say(message)
        self.engine.runAndWait()

    def listen(self, timeout=4):
        try:
            with sr.Microphone() as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=0.6)
                audio = self.recognizer.listen(source, timeout=timeout)
            query = self.recognizer.recognize_google(audio)
            return query.lower()
        except Exception:
            return ''

    def interpret(self, text: str):
        for command, action in self.commands.items():
            if command in text:
                return action()
        return 'Command not recognized.'

    def open_chrome(self):
        if sys.platform.startswith('win'):
            subprocess.Popen(['start', 'chrome'], shell=True)
        else:
            webbrowser.open('https://www.google.com')
        return 'Opening Chrome.'

    def open_youtube(self):
        webbrowser.open('https://www.youtube.com')
        return 'Opening YouTube.'

    def search_python(self):
        webbrowser.open('https://www.google.com/search?q=python')
        return 'Searching Python online.'

    def close_application(self):
        return 'Please manually close the current application.'
