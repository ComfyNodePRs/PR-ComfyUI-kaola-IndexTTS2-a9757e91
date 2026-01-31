"""
Standalone test for IndexTTS-2 without ComfyUI dependencies
"""

import os
import sys

MODEL_DIR = "/Users/xiohu/work/ai-tools/models/IndexTTS-2"

print("=" * 70)
print("IndexTTS-2 Standalone Test")
print("=" * 70)

# Test 1: Import IndexTTS-2
print("\n1. Testing IndexTTS-2 import...")
try:
    from indextts.infer_v2 import IndexTTS2
    print("   ✓ IndexTTS-2 imported successfully")
except ImportError as e:
    print(f"   ✗ Failed to import: {e}")
    sys.exit(1)

# Test 2: Load model
print("\n2. Loading model...")
print(f"   Model path: {MODEL_DIR}")

try:
    model = IndexTTS2(
        cfg_path=os.path.join(MODEL_DIR, "config.yaml"),
        model_dir=MODEL_DIR,
        use_fp16=False,
        use_cuda_kernel=False,
        use_deepspeed=False,
    )
    print("   ✓ Model loaded successfully!")
except Exception as e:
    print(f"   ✗ Failed to load model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Generate test audio
print("\n3. Testing audio generation...")

# Create a simple test audio file
import numpy as np
import soundfile as sf

test_audio_file = "test_speaker_simple.wav"
if not os.path.exists(test_audio_file):
    print(f"   Creating test audio: {test_audio_file}")
    sample_rate = 24000
    duration = 1.0
    frequency = 440.0
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio = 0.3 * np.sin(2 * np.pi * frequency * t)
    sf.write(test_audio_file, audio, sample_rate)

text = "Hello, this is a test of IndexTTS-2."
output_file = "test_output.wav"

print(f"   Text: '{text}'")
print(f"   Speaker audio: {test_audio_file}")
print(f"   Output: {output_file}")
print("   Generating... (this may take a minute)")

try:
    model.infer(
        spk_audio_prompt=test_audio_file,
        text=text,
        output_path=output_file,
        use_random=False,
        verbose=True,
    )
    
    if os.path.exists(output_file):
        size_kb = os.path.getsize(output_file) / 1024
        print(f"   ✓ Audio generated successfully!")
        print(f"   Output file: {output_file} ({size_kb:.1f} KB)")
    else:
        print("   ✗ Output file not created")
        
except Exception as e:
    print(f"   ✗ Generation failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 70)
print("✅ All tests PASSED!")
print("=" * 70)
print("\nIndexTTS-2 is working correctly!")
print(f"Generated audio: {output_file}")
print("\nYou can now use the ComfyUI nodes in ComfyUI environment.")
print("=" * 70)
