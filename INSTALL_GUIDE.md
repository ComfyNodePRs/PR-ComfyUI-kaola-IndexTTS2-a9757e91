# IndexTTS-2 安装问题说明

## 问题

当前 Python 版本: **3.13.9**  
IndexTTS-2 要求: **Python 3.8 - 3.11**

错误信息:
```
RuntimeError: Cannot install on Python version 3.13.9; only versions >=3.8,<3.12 are supported.
```

## 原因

IndexTTS-2 依赖 `numba==0.58.1`，该版本不支持 Python 3.12+

## 解决方案

### 方案 1: 使用 pyenv 切换 Python 版本 (推荐)

```bash
# 安装 Python 3.11
pyenv install 3.11.9

# 在项目目录设置 Python 版本
cd /Users/xiohu/work/ai-tools/comfyui-nodes
pyenv local 3.11.9

# 验证版本
python --version  # 应该显示 Python 3.11.9

# 重新安装 IndexTTS-2
cd index-tts
pip install -e .
```

### 方案 2: 使用 conda 创建虚拟环境

```bash
# 创建 Python 3.11 环境
conda create -n indextts python=3.11 -y
conda activate indextts

# 安装依赖
cd /Users/xiohu/work/ai-tools/comfyui-nodes/index-tts
pip install -e .
```

### 方案 3: 更新 numba 版本 (不推荐)

修改 `index-tts/pyproject.toml`，将 `numba==0.58.1` 改为 `numba>=0.60.0`

但这可能导致兼容性问题。

## 安装步骤 (使用 pyenv)

```bash
# 1. 切换到 Python 3.11
cd /Users/xiohu/work/ai-tools/comfyui-nodes
pyenv local 3.11.9

# 2. 安装 IndexTTS-2
cd index-tts
pip install -e .

# 3. 测试安装
python -c "from indextts.infer_v2 import IndexTTS2; print('✓ IndexTTS-2 installed successfully')"

# 4. 测试 ComfyUI 节点
cd ../ComfyUI-kaola-IndexTTS2
python test_nodes.py
```

## 当前状态

✅ ComfyUI 节点代码已完成  
✅ 模型文件已下载 (/Users/xiohu/work/ai-tools/models/IndexTTS-2)  
✅ Python 依赖已安装 (torch, torchaudio, etc.)  
✅ index-tts 仓库已克隆 (使用 kana112233/index-tts)  
⚠️ IndexTTS-2 核心库未安装 (Python 版本不兼容)

## 下一步

1. 使用 pyenv 切换到 Python 3.11
2. 安装 IndexTTS-2: `pip install -e .`
3. 运行测试: `python test_nodes.py`
