# 手动下载 wav2vec2bert 模型

## 方法 1: 使用 huggingface-cli (推荐)

```bash
# 激活 conda 环境
conda activate indextts

# 下载 wav2vec2bert 模型
huggingface-cli download facebook/w2v-bert-2.0 \
  --local-dir ~/.cache/huggingface/hub/models--facebook--w2v-bert-2.0/snapshots/main

# 或者指定到特定目录
huggingface-cli download facebook/w2v-bert-2.0 \
  --local-dir /Users/xiohu/work/ai-tools/models/w2v-bert-2.0
```

## 方法 2: 使用 Python 脚本

```bash
conda activate indextts
python << 'EOF'
from transformers import AutoModel, AutoFeatureExtractor

# 下载模型和特征提取器
model_name = "facebook/w2v-bert-2.0"
print(f"Downloading {model_name}...")

feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

print("✓ Download complete!")
print(f"Model cached to: ~/.cache/huggingface/hub/")
EOF
```

## 方法 3: 使用 Git LFS (如果你有 Git LFS)

```bash
cd /Users/xiohu/work/ai-tools/models
git lfs install
git clone https://huggingface.co/facebook/w2v-bert-2.0
```

## 下载后测试

下载完成后，运行测试：

```bash
conda activate indextts
cd /Users/xiohu/work/ai-tools/comfyui-nodes/ComfyUI-kaola-IndexTTS2
python test_standalone.py
```

## 模型大小

- **wav2vec2bert**: ~2.32 GB
- 下载位置: `~/.cache/huggingface/hub/models--facebook--w2v-bert-2.0/`

## 注意

这个模型只需要下载一次，之后会自动从缓存加载。
