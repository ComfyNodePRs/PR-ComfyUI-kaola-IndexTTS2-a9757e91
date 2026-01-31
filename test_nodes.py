"""
Complete test script for IndexTTS-2 ComfyUI nodes
Tests model loading and basic inference with the downloaded model
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Model path
MODEL_DIR = "/Users/xiohu/work/ai-tools/models/IndexTTS-2"

def check_dependencies():
    """Check if required dependencies are installed"""
    print("=" * 60)
    print("Checking Dependencies")
    print("=" * 60)
    
    missing = []
    
    try:
        import torch
        print(f"✓ torch: {torch.__version__}")
    except ImportError:
        missing.append("torch")
        print("✗ torch: NOT INSTALLED")
    
    try:
        import torchaudio
        print(f"✓ torchaudio: {torchaudio.__version__}")
    except ImportError:
        missing.append("torchaudio")
        print("✗ torchaudio: NOT INSTALLED")
    
    try:
        import transformers
        print(f"✓ transformers: {transformers.__version__}")
    except ImportError:
        missing.append("transformers")
        print("✗ transformers: NOT INSTALLED")
    
    try:
        import numpy
        print(f"✓ numpy: {numpy.__version__}")
    except ImportError:
        missing.append("numpy")
        print("✗ numpy: NOT INSTALLED")
    
    try:
        import soundfile
        print(f"✓ soundfile: {soundfile.__version__}")
    except ImportError:
        missing.append("soundfile")
        print("✗ soundfile: NOT INSTALLED")
    
    if missing:
        print(f"\n✗ Missing dependencies: {', '.join(missing)}")
        print("\nInstall with: pip install -r requirements.txt")
        return False
    
    print("\n✓ All dependencies installed")
    return True


def check_indextts_installation():
    """Check if IndexTTS-2 is installed"""
    print("\n" + "=" * 60)
    print("Checking IndexTTS-2 Installation")
    print("=" * 60)
    
    try:
        from indextts.infer_v2 import IndexTTS2
        print("✓ IndexTTS-2 is installed")
        return True
    except ImportError as e:
        print(f"✗ IndexTTS-2 is NOT installed")
        print(f"  Error: {e}")
        print("\nInstall IndexTTS-2:")
        print("  git clone https://github.com/index-tts/index-tts.git")
        print("  cd index-tts")
        print("  pip install -U uv")
        print("  uv sync --all-extras")
        return False


def check_model_files():
    """Check if model files exist"""
    print("\n" + "=" * 60)
    print("Checking Model Files")
    print("=" * 60)
    
    print(f"Model directory: {MODEL_DIR}")
    
    if not os.path.exists(MODEL_DIR):
        print(f"✗ Model directory not found: {MODEL_DIR}")
        return False
    
    print("✓ Model directory exists")
    
    required_files = [
        "config.yaml",
        "gpt.pth",
        "s2mel.pth",
        "bpe.model"
    ]
    
    missing = []
    for file in required_files:
        filepath = os.path.join(MODEL_DIR, file)
        if os.path.exists(filepath):
            size = os.path.getsize(filepath)
            size_mb = size / (1024 * 1024)
            print(f"✓ {file} ({size_mb:.1f} MB)")
        else:
            print(f"✗ {file} - NOT FOUND")
            missing.append(file)
    
    if missing:
        print(f"\n✗ Missing files: {', '.join(missing)}")
        return False
    
    print("\n✓ All required model files present")
    return True


def test_model_loading():
    """Test if the model can be loaded"""
    print("\n" + "=" * 60)
    print("Testing Model Loading")
    print("=" * 60)
    
    try:
        from nodes import IndexTTS2ModelLoader
        
        loader = IndexTTS2ModelLoader()
        print("✓ IndexTTS2ModelLoader imported successfully")
        
        print(f"\nLoading model from: {MODEL_DIR}")
        print("⏳ This may take 30-60 seconds...")
        
        result = loader.load_model(
            model_dir=MODEL_DIR,
            use_fp16=False,
            use_cuda_kernel=False,
            use_deepspeed=False
        )
        
        model = result[0]
        print(f"✓ Model loaded successfully!")
        print(f"  Type: {type(model).__name__}")
        
        return model
        
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return None


def create_test_audio():
    """Create a simple test audio file if it doesn't exist"""
    import numpy as np
    import soundfile as sf
    
    test_file = "test_speaker.wav"
    
    if os.path.exists(test_file):
        print(f"✓ Test audio file already exists: {test_file}")
        return test_file
    
    print(f"Creating test audio file: {test_file}")
    
    # Create a simple sine wave (1 second, 24000 Hz)
    sample_rate = 24000
    duration = 1.0
    frequency = 440.0  # A4 note
    
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio = 0.3 * np.sin(2 * np.pi * frequency * t)
    
    sf.write(test_file, audio, sample_rate)
    print(f"✓ Created test audio: {test_file}")
    
    return test_file


def test_voice_clone(model):
    """Test basic voice cloning"""
    if model is None:
        print("\n⚠ Skipping voice clone test (model not loaded)")
        return
    
    print("\n" + "=" * 60)
    print("Testing Voice Cloning")
    print("=" * 60)
    
    try:
        from nodes import IndexTTS2VoiceClone
        import soundfile as sf
        
        # Create or use test audio
        test_audio = create_test_audio()
        
        cloner = IndexTTS2VoiceClone()
        print("✓ IndexTTS2VoiceClone imported")
        
        text = "Hello, this is a test of IndexTTS-2 voice cloning technology."
        print(f"\n📝 Text: '{text}'")
        print(f"🎤 Speaker audio: {test_audio}")
        print("⏳ Generating speech...")
        
        result = cloner.generate(
            model=model,
            text=text,
            spk_audio_prompt=test_audio,
            use_random=False
        )
        
        audio_dict = result[0]
        waveform = audio_dict['waveform']
        sample_rate = audio_dict['sample_rate']
        
        print(f"✓ Audio generated successfully!")
        print(f"  Waveform shape: {waveform.shape}")
        print(f"  Sample rate: {sample_rate} Hz")
        print(f"  Duration: {waveform.shape[-1] / sample_rate:.2f} seconds")
        
        # Save output
        output_file = "output_voice_clone.wav"
        # Remove batch dimension if present
        if waveform.dim() == 3:
            waveform = waveform.squeeze(0)
        
        import torchaudio
        torchaudio.save(output_file, waveform, sample_rate)
        print(f"💾 Saved to: {output_file}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error in voice cloning: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "=" * 70)
    print(" " * 15 + "IndexTTS-2 ComfyUI Nodes Test Suite")
    print("=" * 70)
    
    # Step 1: Check dependencies
    if not check_dependencies():
        print("\n❌ Please install missing dependencies first")
        return
    
    # Step 2: Check IndexTTS-2 installation
    if not check_indextts_installation():
        print("\n❌ Please install IndexTTS-2 first")
        return
    
    # Step 3: Check model files
    if not check_model_files():
        print("\n❌ Please download model files first")
        print(f"\nDownload command:")
        print(f"  hf download IndexTeam/IndexTTS-2 --local-dir={MODEL_DIR}")
        return
    
    # Step 4: Test model loading
    model = test_model_loading()
    if model is None:
        print("\n❌ Model loading failed")
        return
    
    # Step 5: Test voice cloning
    success = test_voice_clone(model)
    
    # Summary
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)
    
    if success:
        print("✅ All tests PASSED!")
        print("\n🎉 IndexTTS-2 nodes are working correctly!")
        print("\nGenerated files:")
        print("  - test_speaker.wav (test input)")
        print("  - output_voice_clone.wav (generated output)")
    else:
        print("❌ Some tests FAILED")
        print("\nPlease check the error messages above")
    
    print("=" * 70)


if __name__ == "__main__":
    main()
