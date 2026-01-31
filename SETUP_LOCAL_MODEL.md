# 配置 wav2vec2bert 本地模型

## 问题
IndexTTS-2 会自动从 HuggingFace 下载 `facebook/w2v-bert-2.0`，但你已经下载到了本地。

## 解决方案：复制到 HuggingFace 缓存

运行以下命令：

```bash
# 创建 HuggingFace 缓存目录
mkdir -p ~/.cache/huggingface/hub

# 复制模型到缓存（使用正确的命名格式）
cp -r /Users/xiohu/work/ai-tools/models/w2v-bert-2.0 \
      ~/.cache/huggingface/hub/models--facebook--w2v-bert-2.0
```

## 验证

复制完成后，运行测试：

```bash
conda activate indextts
cd /Users/xiohu/work/ai-tools/comfyui-nodes/ComfyUI-kaola-IndexTTS2
python test_standalone.py
```

这次应该会直接使用本地模型，不再下载。

## 说明

HuggingFace 的缓存目录结构：
```
~/.cache/huggingface/hub/
└── models--facebook--w2v-bert-2.0/    ← 注意双横线
    ├── config.json
    ├── model.safetensors
    ├── preprocessor_config.json
    └── ...
```

模型名称 `facebook/w2v-bert-2.0` 会被转换为 `models--facebook--w2v-bert-2.0`
