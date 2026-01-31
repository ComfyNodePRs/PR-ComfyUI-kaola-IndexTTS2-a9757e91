"""
Test IndexTTS-2 with direct local model paths - no cache needed
"""

import os
import sys

MODEL_DIR = "/Users/xiohu/work/ai-tools/models/IndexTTS-2"
W2V_BERT_DIR = "/Users/xiohu/work/ai-tools/models/w2v-bert-2.0"

print("=" * 70)
print("IndexTTS-2 Test - Direct Local Paths")
print("=" * 70)

# Patch transformers to use local path
print("\n1. Configuring to use local models...")
print(f"   IndexTTS-2: {MODEL_DIR}")
print(f"   wav2vec2bert: {W2V_BERT_DIR}")

# Set environment to prefer local files
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# Monkey patch AutoModel to use local path
from transformers import AutoModel, AutoFeatureExtractor
original_from_pretrained = AutoModel.from_pretrained

def patched_from_pretrained(model_name_or_path, **kwargs):
    if "w2v-bert" in str(model_name_or_path).lower():
        print(f"   → Redirecting to local: {W2V_BERT_DIR}")
        return original_from_pretrained(W2V_BERT_DIR, local_files_only=True, **kwargs)
    return original_from_pretrained(model_name_or_path, **kwargs)

AutoModel.from_pretrained = patched_from_pretrained

# Also patch AutoFeatureExtractor
original_extractor = AutoFeatureExtractor.from_pretrained

def patched_extractor(model_name_or_path, **kwargs):
    if "w2v-bert" in str(model_name_or_path).lower():
        return original_extractor(W2V_BERT_DIR, local_files_only=True, **kwargs)
    return original_extractor(model_name_or_path, **kwargs)

AutoFeatureExtractor.from_pretrained = patched_extractor

print("   ✓ Configured to use local models")

# Load model
print("\n2. Loading IndexTTS-2...")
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

# Test inference
print("\n3. Testing inference...")
try:
    import numpy as np
    import soundfile as sf
    
    # Create test audio
    test_audio = "test_local.wav"
    if not os.path.exists(test_audio):
        sr = 24000
        t = np.linspace(0, 1.0, sr)
        audio = 0.3 * np.sin(2 * np.pi * 440 * t)
        sf.write(test_audio, audio, sr)
    
    output = "output_local.wav"
    text = "Hello, this is a test using local models only."
    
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
print("✅ SUCCESS! IndexTTS-2 works with local models!")
print("=" * 70)
print("\nNo cache needed - all models loaded from local paths.")
print("You can now use the ComfyUI nodes!")
print("=" * 70)
