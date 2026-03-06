"""
Voice Engine for Text-to-Speech
Simple TTS functionality using pyttsx3 or gTTS
"""

try:
    import pyttsx3
    PYTTSX3_AVAILABLE = True
except ImportError:
    PYTTSX3_AVAILABLE = False

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False

import os
import tempfile


class VoiceAdvocate:
    """Text-to-Speech engine for the RAG AI Agent"""
    
    def __init__(self, speed: int = 150, voice_id: int = 0):
        """
        Initialize voice engine
        
        Args:
            speed: Speech rate (words per minute)
            voice_id: Voice index (0 = male, 1 = female on most systems)
        """
        self.speed = speed
        self.engine = None
        self.use_gtts = False
        
        # Try pyttsx3 first (offline)
        if PYTTSX3_AVAILABLE:
            try:
                self.engine = pyttsx3.init()
                self.engine.setProperty('rate', speed)
                voices = self.engine.getProperty('voices')
                if voices:
                    self.engine.setProperty('voice', voices[voice_id].id)
                self.use_gtts = False
                print("Using pyttsx3 for text-to-speech")
            except Exception as e:
                print(f"pyttsx3 initialization failed: {e}")
                self.engine = None
        
        # Fall back to gTTS (online)
        if not self.engine and GTTS_AVAILABLE:
            self.use_gtts = True
            print("Using gTTS for text-to-speech")
    
    def speak(self, text: str, save_file: str = None):
        """
        Speak the given text
        
        Args:
            text: Text to speak
            save_file: Optional path to save audio file
        """
        if not text:
            return
        
        if self.use_gtts:
            self._speak_gtts(text, save_file)
        elif self.engine:
            self._speak_pyttsx3(text)
        else:
            print(f"[TTS] {text}")
    
    def _speak_pyttsx3(self, text: str):
        """Speak using pyttsx3"""
        try:
            self.engine.say(text)
            self.engine.runAndWait()
        except Exception as e:
            print(f"Error speaking: {e}")
    
    def _speak_gtts(self, text: str, save_file: str = None):
        """Speak using gTTS"""
        try:
            tts = gTTS(text=text, lang='en')
            
            if save_file:
                tts.save(save_file)
            else:
                # Save to temp file and play
                with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp:
                    temp_file = tmp.name
                
                tts.save(temp_file)
                
                # Play audio (platform dependent)
                if os.name == 'nt':  # Windows
                    import winsound
                    winsound.PlaySound(temp_file, winsound.SND_FILENAME)
                else:  # macOS/Linux
                    import subprocess
                    if os.uname().sysname == 'Darwin':  # macOS
                        subprocess.call(['afplay', temp_file])
                    else:  # Linux
                        subprocess.call(['mpg123', temp_file])
                
                # Cleanup
                os.remove(temp_file)
                
        except Exception as e:
            print(f"gTTS error: {e}")
    
    def set_speed(self, speed: int):
        """Change speech speed"""
        self.speed = speed
        if self.engine:
            self.engine.setProperty('rate', speed)
    
    def stop(self):
        """Stop speaking"""
        if self.engine:
            self.engine.stop()


class VoiceInput:
    """Speech-to-Text functionality (placeholder)"""
    
    def __init__(self):
        """Initialize speech recognition"""
        self.recognizer = None
        # Could add speech_recognition library here
    
    def listen(self, timeout: int = 5) -> str:
        """
        Listen for speech input
        
        Args:
            timeout: Listening timeout in seconds
            
        Returns:
            Recognized text
        """
        # Placeholder - would need speech_recognition library
        return ""
