"""
ComfyUI-kaola-IndexTTS2
ComfyUI custom nodes for IndexTTS-2 zero-shot text-to-speech synthesis
"""

from .nodes import (
    IndexTTS2ModelLoader,
    IndexTTS2VoiceClone,
    IndexTTS2EmotionAudio,
    IndexTTS2EmotionVector,
    IndexTTS2EmotionText,
    IndexTTS2SaveAudio,
)

NODE_CLASS_MAPPINGS = {
    "IndexTTS2ModelLoader": IndexTTS2ModelLoader,
    "IndexTTS2VoiceClone": IndexTTS2VoiceClone,
    "IndexTTS2EmotionAudio": IndexTTS2EmotionAudio,
    "IndexTTS2EmotionVector": IndexTTS2EmotionVector,
    "IndexTTS2EmotionText": IndexTTS2EmotionText,
    "IndexTTS2SaveAudio": IndexTTS2SaveAudio,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "IndexTTS2ModelLoader": "IndexTTS2 Model Loader",
    "IndexTTS2VoiceClone": "IndexTTS2 Voice Clone",
    "IndexTTS2EmotionAudio": "IndexTTS2 Emotion (Audio)",
    "IndexTTS2EmotionVector": "IndexTTS2 Emotion (Vector)",
    "IndexTTS2EmotionText": "IndexTTS2 Emotion (Text)",
    "IndexTTS2SaveAudio": "IndexTTS2 Save Audio",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
