"""
Test script for IndexTTS-2 ComfyUI nodes
"""

import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_model_loading():
    """Test if the model loader works"""
    print("=" * 60)
    print("Testing IndexTTS2 Model Loader")
    print("=" * 60)
    
    try:
        from nodes import IndexTTS2ModelLoader
        
        loader = IndexTTS2ModelLoader()
        print("✓ IndexTTS2ModelLoader imported successfully")
        
        # Test with absolute path
        model_dir = "/Users/xiohu/work/ai-tools/models/IndexTTS-2"
        
        print(f"\nAttempting to load model from: {model_dir}")
        print("This may take a while...")
        
        result = loader.load_model(
            model_dir=model_dir,
            use_fp16=False,
            use_cuda_kernel=False,
            use_deepspeed=False
        )
        
        model = result[0]
        print(f"✓ Model loaded successfully: {type(model)}")
        
        return model
        
    except ImportError as e:
        print(f"✗ Import error: {e}")
        print("\nMake sure IndexTTS-2 is installed:")
        print("  cd index-tts && uv sync --all-extras")
        return None
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_voice_clone(model):
    """Test basic voice cloning"""
    if model is None:
        print("\nSkipping voice clone test (model not loaded)")
        return
    
    print("\n" + "=" * 60)
    print("Testing IndexTTS2 Voice Clone")
    print("=" * 60)
    
    try:
        from nodes import IndexTTS2VoiceClone
        import os
        
        # Check if we have example audio
        # You'll need to provide a sample audio file
        example_audio = "test_speaker.wav"
        
        if not os.path.exists(example_audio):
            print(f"✗ Test audio not found: {example_audio}")
            print("  Please provide a sample audio file to test voice cloning")
            return
        
        cloner = IndexTTS2VoiceClone()
        print("✓ IndexTTS2VoiceClone imported successfully")
        
        text = "Hello, this is a test of IndexTTS-2 voice cloning."
        print(f"\nGenerating speech for: '{text}'")
        
        result = cloner.generate(
            model=model,
            text=text,
            spk_audio_prompt=example_audio,
            use_random=False
        )
        
        audio_dict = result[0]
        print(f"✓ Audio generated successfully")
        print(f"  Waveform shape: {audio_dict['waveform'].shape}")
        print(f"  Sample rate: {audio_dict['sample_rate']}")
        
    except Exception as e:
        print(f"✗ Error in voice cloning: {e}")
        import traceback
        traceback.print_exc()


def test_emotion_vector(model):
    """Test emotion vector control"""
    if model is None:
        print("\nSkipping emotion vector test (model not loaded)")
        return
    
    print("\n" + "=" * 60)
    print("Testing IndexTTS2 Emotion Vector")
    print("=" * 60)
    
    try:
        from nodes import IndexTTS2EmotionVector
        
        example_audio = "test_speaker.wav"
        if not os.path.exists(example_audio):
            print(f"✗ Test audio not found: {example_audio}")
            return
        
        emotion_node = IndexTTS2EmotionVector()
        print("✓ IndexTTS2EmotionVector imported successfully")
        
        text = "Wow! This is amazing!"
        print(f"\nGenerating emotional speech: '{text}'")
        print("Emotion: surprised (0.45)")
        
        result = emotion_node.generate(
            model=model,
            text=text,
            spk_audio_prompt=example_audio,
            happy=0.0,
            angry=0.0,
            sad=0.0,
            afraid=0.0,
            disgusted=0.0,
            melancholic=0.0,
            surprised=0.45,
            calm=0.0,
            use_random=False
        )
        
        audio_dict = result[0]
        print(f"✓ Emotional audio generated successfully")
        print(f"  Waveform shape: {audio_dict['waveform'].shape}")
        print(f"  Sample rate: {audio_dict['sample_rate']}")
        
    except Exception as e:
        print(f"✗ Error in emotion vector: {e}")
        import traceback
        traceback.print_exc()


def main():
    print("\n" + "=" * 60)
    print("IndexTTS-2 ComfyUI Nodes Test Suite")
    print("=" * 60)
    
    # Test 1: Model Loading
    model = test_model_loading()
    
    # Test 2: Voice Cloning (requires sample audio)
    # test_voice_clone(model)
    
    # Test 3: Emotion Vector (requires sample audio)
    # test_emotion_vector(model)
    
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    
    if model is not None:
        print("✓ Model loading: PASSED")
        print("\nNote: Voice cloning and emotion tests require a sample audio file.")
        print("Create a 'test_speaker.wav' file and uncomment the test functions.")
    else:
        print("✗ Model loading: FAILED")
        print("\nPlease check:")
        print("1. IndexTTS-2 is installed (cd index-tts && uv sync --all-extras)")
        print("2. Model files are in /Users/xiohu/work/ai-tools/models/IndexTTS-2")
        print("3. config.yaml exists in the model directory")
    
    print("=" * 60)


if __name__ == "__main__":
    main()
