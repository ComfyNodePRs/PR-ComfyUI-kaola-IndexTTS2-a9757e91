"""
Simplified test to check if we can use IndexTTS-2 model directly
This will help us understand what's needed before wrapping it in ComfyUI nodes
"""

import os
import sys

MODEL_DIR = "/Users/xiohu/work/ai-tools/models/IndexTTS-2"

print("=" * 70)
print("IndexTTS-2 Model Check")
print("=" * 70)

# Check model files
print(f"\n📁 Model directory: {MODEL_DIR}")
if not os.path.exists(MODEL_DIR):
    print(f"❌ Model directory not found!")
    sys.exit(1)

print("✓ Model directory exists\n")

# List important files
important_files = [
    "config.yaml",
    "gpt.pth", 
    "s2mel.pth",
    "bpe.model",
    "feat1.pt",
    "feat2.pt"
]

print("Model files:")
for file in important_files:
    filepath = os.path.join(MODEL_DIR, file)
    if os.path.exists(filepath):
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        print(f"  ✓ {file:20s} ({size_mb:>8.1f} MB)")
    else:
        print(f"  ✗ {file:20s} MISSING")

# Check for subdirectories
print("\nSubdirectories:")
for item in os.listdir(MODEL_DIR):
    item_path = os.path.join(MODEL_DIR, item)
    if os.path.isdir(item_path):
        print(f"  📂 {item}")

print("\n" + "=" * 70)
print("Next Steps:")
print("=" * 70)
print("""
To use IndexTTS-2, you need to:

1. Clone the IndexTTS-2 repository:
   cd /Users/xiohu/work/ai-tools
   git clone https://github.com/index-tts/index-tts.git

2. Install IndexTTS-2:
   cd index-tts
   pip install -U uv
   uv sync --all-extras

3. Then you can test the model with:
   python test_with_indextts.py

The model files are ready at: {MODEL_DIR}
""")

print("=" * 70)
