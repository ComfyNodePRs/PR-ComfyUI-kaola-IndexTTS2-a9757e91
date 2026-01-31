"""
IndexTTS-2 ComfyUI Nodes
Provides nodes for zero-shot text-to-speech synthesis with emotion control
"""

import os
import sys
import tempfile
import time

import torch
import torchaudio
import numpy as np
from pathlib import Path
import folder_paths


def get_device_info():
    """
    Automatically detect and return the best available device.
    Returns: dict with device info and recommended settings
    """
    device_info = {
        "device": "cpu",
        "device_name": "CPU",
        "supports_fp16": False,
        "supports_cuda_kernel": False,
    }
    
    # Check for CUDA (NVIDIA GPU)
    if torch.cuda.is_available():
        device_info["device"] = "cuda"
        device_info["device_name"] = torch.cuda.get_device_name(0)
        device_info["supports_fp16"] = True
        device_info["supports_cuda_kernel"] = True
        device_info["vram_gb"] = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    
    # Check for MPS (Apple Silicon)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device_info["device"] = "mps"
        device_info["device_name"] = "Apple Silicon (MPS)"
        device_info["supports_fp16"] = True
        device_info["supports_cuda_kernel"] = False
    
    return device_info


class IndexTTS2ModelLoader:
    """Load IndexTTS-2 model with configurable optimization settings"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_dir": ("STRING", {
                    "default": "IndexTTS-2",
                    "multiline": False,
                }),
                "device": (["auto", "cuda", "mps", "cpu"], {"default": "auto"}),
                "use_fp16": ("BOOLEAN", {"default": False}),
                "use_cuda_kernel": ("BOOLEAN", {"default": False}),
                "use_deepspeed": ("BOOLEAN", {"default": False}),
            }
        }
    
    RETURN_TYPES = ("INDEXTTS2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "audio/IndexTTS2"
    
    def load_model(self, model_dir, device, use_fp16, use_cuda_kernel, use_deepspeed):
        """Load the IndexTTS-2 model with automatic device detection"""
        try:
            from indextts.infer_v2 import IndexTTS2
        except ImportError:
            raise ImportError(
                "IndexTTS-2 is not installed. Please install it from: "
                "https://github.com/kana112233/index-tts"
            )
        
        # Auto-detect device if needed
        if device == "auto":
            device_info = get_device_info()
            detected_device = device_info["device"]
            device_name = device_info["device_name"]
            
            # Auto-enable optimizations based on device
            if not use_fp16 and device_info["supports_fp16"]:
                use_fp16 = True
                print(f"Auto-enabled FP16 for {device_name}")
            
            if not use_cuda_kernel and device_info["supports_cuda_kernel"]:
                use_cuda_kernel = True
                print(f"Auto-enabled CUDA kernels for {device_name}")
            
            print(f"Auto-detected device: {device_name}")
        else:
            detected_device = device
            print(f"Using manually selected device: {device}")
        
        # Resolve model path
        if not os.path.isabs(model_dir):
            # Try ComfyUI models directory first
            models_base = folder_paths.models_dir
            full_path = os.path.join(models_base, model_dir)
            
            if not os.path.exists(full_path):
                # Try relative to custom_nodes directory
                custom_nodes_dir = os.path.dirname(os.path.abspath(__file__))
                full_path = os.path.join(custom_nodes_dir, model_dir)
            
            model_dir = full_path
        
        # Validate model directory
        if not os.path.exists(model_dir):
            raise FileNotFoundError(
                f"Model directory not found: {model_dir}\n"
                f"Please download the model using:\n"
                f"huggingface-cli download IndexTeam/IndexTTS-2 --local-dir={model_dir}"
            )
        
        config_path = os.path.join(model_dir, "config.yaml")
        if not os.path.exists(config_path):
            raise FileNotFoundError(
                f"config.yaml not found in {model_dir}\n"
                f"Please ensure the model is properly downloaded."
            )
        
        print(f"Loading IndexTTS-2 model from: {model_dir}")
        print(f"Device: {detected_device}, FP16: {use_fp16}, CUDA Kernel: {use_cuda_kernel}, DeepSpeed: {use_deepspeed}")
        
        # Load model
        model = IndexTTS2(
            cfg_path=config_path,
            model_dir=model_dir,
            use_fp16=use_fp16,
            use_cuda_kernel=use_cuda_kernel,
            use_deepspeed=use_deepspeed,
        )
        
        return (model,)


class IndexTTS2VoiceClone:
    """Basic voice cloning with single reference audio"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("INDEXTTS2_MODEL",),
                "text": ("STRING", {
                    "default": "Hello, this is a test of voice cloning.",
                    "multiline": True,
                }),
                "spk_audio_prompt": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
                "use_random": ("BOOLEAN", {"default": False}),
            }
        }
    
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "audio/IndexTTS2"
    
    def generate(self, model, text, spk_audio_prompt, use_random):
        """Generate speech with voice cloning"""
        import tempfile
        
        if not spk_audio_prompt or not os.path.exists(spk_audio_prompt):
            raise ValueError(f"Speaker audio prompt not found: {spk_audio_prompt}")
        
        # Create temporary output file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            output_path = tmp.name
        
        try:
            # Generate audio
            model.infer(
                spk_audio_prompt=spk_audio_prompt,
                text=text,
                output_path=output_path,
                use_random=use_random,
                verbose=True,
            )
            
            # Load generated audio
            waveform, sample_rate = torchaudio.load(output_path)
            
            # Return in ComfyUI audio format
            audio_dict = {
                "waveform": waveform.unsqueeze(0),  # Add batch dimension
                "sample_rate": sample_rate,
            }
            
            return (audio_dict,)
            
        finally:
            # Clean up temporary file
            if os.path.exists(output_path):
                os.unlink(output_path)


class IndexTTS2EmotionAudio:
    """Voice synthesis with separate emotion reference audio"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("INDEXTTS2_MODEL",),
                "text": ("STRING", {
                    "default": "This is an emotional speech synthesis test.",
                    "multiline": True,
                }),
                "spk_audio_prompt": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
                "emo_audio_prompt": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
                "emo_alpha": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1,
                }),
                "use_random": ("BOOLEAN", {"default": False}),
            }
        }
    
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "audio/IndexTTS2"
    
    def generate(self, model, text, spk_audio_prompt, emo_audio_prompt, emo_alpha, use_random):
        """Generate speech with emotion from audio reference"""
        import tempfile
        
        if not spk_audio_prompt or not os.path.exists(spk_audio_prompt):
            raise ValueError(f"Speaker audio prompt not found: {spk_audio_prompt}")
        
        if not emo_audio_prompt or not os.path.exists(emo_audio_prompt):
            raise ValueError(f"Emotion audio prompt not found: {emo_audio_prompt}")
        
        # Create temporary output file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            output_path = tmp.name
        
        try:
            # Generate audio
            model.infer(
                spk_audio_prompt=spk_audio_prompt,
                text=text,
                output_path=output_path,
                emo_audio_prompt=emo_audio_prompt,
                emo_alpha=emo_alpha,
                use_random=use_random,
                verbose=True,
            )
            
            # Load generated audio
            waveform, sample_rate = torchaudio.load(output_path)
            
            # Return in ComfyUI audio format
            audio_dict = {
                "waveform": waveform.unsqueeze(0),
                "sample_rate": sample_rate,
            }
            
            return (audio_dict,)
            
        finally:
            # Clean up temporary file
            if os.path.exists(output_path):
                os.unlink(output_path)


class IndexTTS2EmotionVector:
    """Control emotions via 8-dimensional vector"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("INDEXTTS2_MODEL",),
                "text": ("STRING", {
                    "default": "This speech has controlled emotions.",
                    "multiline": True,
                }),
                "spk_audio_prompt": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
                "happy": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "angry": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "sad": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "afraid": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "disgusted": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "melancholic": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "surprised": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "calm": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "use_random": ("BOOLEAN", {"default": False}),
            }
        }
    
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "audio/IndexTTS2"
    
    def generate(self, model, text, spk_audio_prompt, happy, angry, sad, afraid, 
                 disgusted, melancholic, surprised, calm, use_random):
        """Generate speech with emotion vector control"""
        import tempfile
        
        if not spk_audio_prompt or not os.path.exists(spk_audio_prompt):
            raise ValueError(f"Speaker audio prompt not found: {spk_audio_prompt}")
        
        # Build emotion vector
        emo_vector = [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
        
        # Create temporary output file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            output_path = tmp.name
        
        try:
            # Generate audio
            model.infer(
                spk_audio_prompt=spk_audio_prompt,
                text=text,
                output_path=output_path,
                emo_vector=emo_vector,
                use_random=use_random,
                verbose=True,
            )
            
            # Load generated audio
            waveform, sample_rate = torchaudio.load(output_path)
            
            # Return in ComfyUI audio format
            audio_dict = {
                "waveform": waveform.unsqueeze(0),
                "sample_rate": sample_rate,
            }
            
            return (audio_dict,)
            
        finally:
            # Clean up temporary file
            if os.path.exists(output_path):
                os.unlink(output_path)


class IndexTTS2EmotionText:
    """Control emotions via natural language description"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("INDEXTTS2_MODEL",),
                "text": ("STRING", {
                    "default": "This is an emotionally expressive speech.",
                    "multiline": True,
                }),
                "spk_audio_prompt": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
                "use_emo_text": ("BOOLEAN", {"default": True}),
                "emo_alpha": ("FLOAT", {
                    "default": 0.6,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.1,
                }),
                "use_random": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "emo_text": ("STRING", {
                    "default": "",
                    "multiline": True,
                }),
            }
        }
    
    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "audio/IndexTTS2"
    
    def generate(self, model, text, spk_audio_prompt, use_emo_text, emo_alpha, 
                 use_random, emo_text=""):
        """Generate speech with text-based emotion control"""
        import tempfile
        
        if not spk_audio_prompt or not os.path.exists(spk_audio_prompt):
            raise ValueError(f"Speaker audio prompt not found: {spk_audio_prompt}")
        
        # Create temporary output file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            output_path = tmp.name
        
        try:
            # Prepare kwargs
            kwargs = {
                "spk_audio_prompt": spk_audio_prompt,
                "text": text,
                "output_path": output_path,
                "use_emo_text": use_emo_text,
                "emo_alpha": emo_alpha,
                "use_random": use_random,
                "verbose": True,
            }
            
            # Add emo_text if provided
            if emo_text and emo_text.strip():
                kwargs["emo_text"] = emo_text
            
            # Generate audio
            model.infer(**kwargs)
            
            # Load generated audio
            waveform, sample_rate = torchaudio.load(output_path)
            
            # Return in ComfyUI audio format
            audio_dict = {
                "waveform": waveform.unsqueeze(0),
                "sample_rate": sample_rate,
            }
            
            return (audio_dict,)
            
        finally:
            # Clean up temporary file
            if os.path.exists(output_path):
                os.unlink(output_path)


class IndexTTS2SaveAudio:
    """Save generated audio to file"""
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "filename_prefix": ("STRING", {
                    "default": "IndexTTS2",
                    "multiline": False,
                }),
            }
        }
    
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filepath",)
    FUNCTION = "save_audio"
    CATEGORY = "audio/IndexTTS2"
    OUTPUT_NODE = True
    
    def save_audio(self, audio, filename_prefix):
        """Save audio to output directory"""
        import time
        
        # Get output directory
        output_dir = folder_paths.get_output_directory()
        
        # Create filename with timestamp
        timestamp = int(time.time())
        filename = f"{filename_prefix}_{timestamp}.wav"
        filepath = os.path.join(output_dir, filename)
        
        # Extract waveform and sample rate
        waveform = audio["waveform"]
        sample_rate = audio["sample_rate"]
        
        # Remove batch dimension if present
        if waveform.dim() == 3:
            waveform = waveform.squeeze(0)
        
        # Save audio
        torchaudio.save(filepath, waveform, sample_rate)
        
        print(f"Audio saved to: {filepath}")
        
        return (filepath,)
