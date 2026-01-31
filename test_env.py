"""
Final test with environment variable for local model
"""

import os

# Set local model paths
os.environ["W2V_BERT_PATH"] = "/Users/xiohu/work/ai-tools/models/w2v-bert-2.0"

MODEL_DIR = "/Users/xiohu/work/ai-tools/models/IndexTTS-2"

print("=" * 70)
print("IndexTTS-2 Final Test - Local Models")
print("=" * 70)
print(f"\nModel paths:")
print(f"  IndexTTS-2: {MODEL_DIR}")
print(f"  wav2vec2bert: {os.environ['W2V_BERT_PATH']}")

print("\n1. Loading IndexTTS-2...")
try:
    from indextts.infer_v2 import IndexTTS2
    
    model = IndexTTS2(
        cfg_path=os.path.join(MODEL_DIR, "config.yaml"),
        model_dir=MODEL_DIR,
        use_fp16=False,
        use_cuda_kernel=False,
        use_deepspeed=False,
    )
    print("   ✓ Model loaded successfully!")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n2. Testing inference...")
try:
    import numpy as np
    import soundfile as sf
    
    # Create test audio
    test_audio = "test_env.wav"
    sr = 24000
    t = np.linspace(0, 1.0, sr)
    audio = 0.3 * np.sin(2 * np.pi * 440 * t)
    sf.write(test_audio, audio, sr)
    
    output = "output_env.wav"
    text = "This is the final test of IndexTTS-2 with local models."
    
    print(f"   Text: '{text}'")
    print("   Generating...")
    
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
    else:
        print("   ✗ Output file not created")
        exit(1)
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n" + "=" * 70)
print("✅ SUCCESS! IndexTTS-2 is fully functional!")
print("=" * 70)
print("\nAll models loaded from local paths - no cache needed!")
print("You can now use the ComfyUI nodes!")
print("=" * 70)
