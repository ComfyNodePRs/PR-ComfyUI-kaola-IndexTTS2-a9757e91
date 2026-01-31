"""
Test IndexTTS-2 with explicit local model path
"""

import os

MODEL_DIR = "/Users/xiohu/work/ai-tools/models/IndexTTS-2"
W2V_BERT_DIR = "/Users/xiohu/work/ai-tools/models/w2v-bert-2.0"

print("=" * 70)
print("IndexTTS-2 Test with Local wav2vec2bert")
print("=" * 70)

# Set environment to use local model
os.environ["TRANSFORMERS_OFFLINE"] = "1"  # Force offline mode
os.environ["HF_DATASETS_OFFLINE"] = "1"

print(f"\nModel paths:")
print(f"  IndexTTS-2: {MODEL_DIR}")
print(f"  wav2vec2bert: {W2V_BERT_DIR}")

# Test model loading
print("\n1. Loading IndexTTS-2 model...")
try:
    from indextts.infer_v2 import IndexTTS2
    
    # Patch the model path before loading
    import sys
    from unittest.mock import patch
    
    def mock_from_pretrained(model_name, **kwargs):
        """Mock function to use local model"""
        if "w2v-bert" in model_name:
            print(f"   → Using local wav2vec2bert from: {W2V_BERT_DIR}")
            from transformers import Wav2Vec2BertModel, Wav2Vec2BertProcessor
            model = Wav2Vec2BertModel.from_pretrained(W2V_BERT_DIR, local_files_only=True)
            return model
        # For other models, use default behavior
        from transformers import AutoModel
        return AutoModel.from_pretrained(model_name, **kwargs)
    
    # Apply patch
    with patch('transformers.AutoModel.from_pretrained', side_effect=mock_from_pretrained):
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
    
    print("\n" + "=" * 70)
    print("Alternative: Set HF_HOME environment variable")
    print("=" * 70)
    print(f"""
Before running Python, set:

export HF_HOME={os.path.dirname(W2V_BERT_DIR)}

Or copy the model to HuggingFace cache:

mkdir -p ~/.cache/huggingface/hub
cp -r {W2V_BERT_DIR} ~/.cache/huggingface/hub/models--facebook--w2v-bert-2.0

Then the model will be found automatically.
""")
    exit(1)

print("\n" + "=" * 70)
print("✅ Success! Model is ready to use.")
print("=" * 70)
