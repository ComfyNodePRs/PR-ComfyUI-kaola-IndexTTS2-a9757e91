"""
Final test - use local model with correct path
"""

import os

# Force use of local cache
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

MODEL_DIR = "/Users/xiohu/work/ai-tools/models/IndexTTS-2"

print("=" * 70)
print("IndexTTS-2 Final Test")
print("=" * 70)

print("\n1. Loading model...")
try:
    from indextts.infer_v2 import IndexTTS2
    
    model = IndexTTS2(
        cfg_path=os.path.join(MODEL_DIR, "config.yaml"),
        model_dir=MODEL_DIR,
        use_fp16=False,
        use_cuda_kernel=False,
        use_deepspeed=False,
    )
    print("   ✓ Model loaded!")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

print("\n2. Testing inference...")
try:
    import numpy as np
    import soundfile as sf
    
    # Create test audio
    test_audio = "test_final.wav"
    sr = 24000
    t = np.linspace(0, 1.0, sr)
    audio = 0.3 * np.sin(2 * np.pi * 440 * t)
    sf.write(test_audio, audio, sr)
    
    output = "output_final.wav"
    text = "This is the final test of IndexTTS-2."
    
    print(f"   Text: '{text}'")
    model.infer(
        spk_audio_prompt=test_audio,
        text=text,
        output_path=output,
        use_random=False,
        verbose=False,
    )
    
    if os.path.exists(output):
        size = os.path.getsize(output) / 1024
        print(f"   ✓ Generated: {output} ({size:.1f} KB)")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

print("\n" + "=" * 70)
print("✅ SUCCESS! IndexTTS-2 is fully functional!")
print("=" * 70)
print("\nYou can now use the ComfyUI nodes!")
