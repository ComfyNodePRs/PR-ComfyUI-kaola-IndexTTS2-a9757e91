# ComfyUI-kaola-IndexTTS2

ComfyUI custom nodes for **IndexTTS-2**, a state-of-the-art zero-shot text-to-speech system with advanced emotion control capabilities.

## Features

✨ **Zero-Shot Voice Cloning** - Clone any voice with just a few seconds of reference audio

🎭 **Advanced Emotion Control** - Control emotions through multiple modalities:
- Audio reference (use emotional speech samples)
- 8-dimensional emotion vectors (precise control)
- Natural language descriptions (user-friendly)

🎯 **Speaker-Emotion Disentanglement** - Independent control over timbre and emotion

⚡ **Performance Optimizations** - FP16, DeepSpeed, and CUDA kernel support

## Installation

### Method 1: ComfyUI Manager (Recommended)

1. Install [ComfyUI Manager](https://github.com/ltdrdata/ComfyUI-Manager)
2. Search for "IndexTTS-2" in the Custom Nodes Manager
3. Click Install
4. Restart ComfyUI

### Method 2: Manual Installation

Clone this repository into your ComfyUI custom nodes directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/YOUR_USERNAME/ComfyUI-kaola-IndexTTS2.git
cd ComfyUI-kaola-IndexTTS2
```

## Example Workflow

The included [example_workflow.json](examples/example_workflow.json) demonstrates:

### Step 1: Install Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

### Step 2: Install IndexTTS-2

> [!IMPORTANT]
> **Python Version Requirement**: IndexTTS-2 requires Python 3.8-3.11. It does NOT support Python 3.12+.
> 
> If you're using Python 3.12+, create a virtual environment with Python 3.11:
> ```bash
> # Using pyenv
> pyenv install 3.11.9
> pyenv local 3.11.9
> 
> # Or using conda
> conda create -n indextts python=3.11
> conda activate indextts
> ```

Follow the official installation guide from the [IndexTTS-2 repository](https://github.com/kana112233/index-tts):

```bash
# Clone IndexTTS-2 repository
git clone https://github.com/kana112233/index-tts.git
cd index-tts

# Install dependencies (skip LFS files if needed)
GIT_LFS_SKIP_SMUDGE=1 git checkout -f
pip install -e .
```

### Step 3: Download Model Weights

Download the IndexTTS-2 model to your ComfyUI models directory:

```bash
# Using huggingface-cli
uv tool install "huggingface-hub[cli,hf_xet]"
hf download IndexTeam/IndexTTS-2 --local-dir=ComfyUI/models/IndexTTS-2

# Or using modelscope
uv tool install "modelscope"
modelscope download --model IndexTeam/IndexTTS-2 --local_dir ComfyUI/models/IndexTTS-2
```

## Available Nodes

### 1. IndexTTS2 Model Loader

Loads the IndexTTS-2 model with configurable optimization settings.

**Inputs:**
- `model_dir` - Path to model directory (default: `IndexTTS-2`)
- `use_fp16` - Enable FP16 for lower VRAM usage
- `use_cuda_kernel` - Enable compiled CUDA kernels
- `use_deepspeed` - Enable DeepSpeed acceleration

**Outputs:**
- `model` - Loaded IndexTTS2 model instance

### 2. IndexTTS2 Voice Clone

Basic voice cloning with a single reference audio file.

**Inputs:**
- `model` - IndexTTS2 model from loader
- `text` - Text to synthesize
- `spk_audio_prompt` - Path to speaker reference audio
- `use_random` - Enable randomness in generation

**Outputs:**
- `audio` - Generated audio

### 3. IndexTTS2 Emotion (Audio)

Voice synthesis with separate emotion reference audio.

**Inputs:**
- `model` - IndexTTS2 model
- `text` - Text to synthesize
- `spk_audio_prompt` - Speaker reference audio
- `emo_audio_prompt` - Emotion reference audio
- `emo_alpha` - Emotion strength (0.0-1.0)
- `use_random` - Enable randomness

**Outputs:**
- `audio` - Generated audio

### 4. IndexTTS2 Emotion (Vector)

Control emotions via 8-dimensional vector.

**Inputs:**
- `model` - IndexTTS2 model
- `text` - Text to synthesize
- `spk_audio_prompt` - Speaker reference audio
- `happy`, `angry`, `sad`, `afraid`, `disgusted`, `melancholic`, `surprised`, `calm` - Emotion intensities (0.0-1.0)
- `use_random` - Enable randomness

**Outputs:**
- `audio` - Generated audio

**Emotion Vector Format:**
`[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]`

### 5. IndexTTS2 Emotion (Text)

Control emotions via natural language description.

**Inputs:**
- `model` - IndexTTS2 model
- `text` - Text to synthesize
- `spk_audio_prompt` - Speaker reference audio
- `use_emo_text` - Auto-extract emotion from main text
- `emo_text` - Optional separate emotion description
- `emo_alpha` - Emotion strength (0.0-1.0, recommended: 0.6)
- `use_random` - Enable randomness

**Outputs:**
- `audio` - Generated audio

### 6. IndexTTS2 Save Audio

Save generated audio to file.

**Inputs:**
- `audio` - Audio from generation nodes
- `filename_prefix` - Output filename prefix

**Outputs:**
- `filepath` - Path to saved file

## Usage Examples

### Basic Voice Cloning

1. Add **IndexTTS2 Model Loader** node
2. Add **IndexTTS2 Voice Clone** node
3. Connect model output to voice clone input
4. Set speaker audio path and text
5. Add **IndexTTS2 Save Audio** to save output

### Emotion Control with Audio Reference

1. Load model with **IndexTTS2 Model Loader**
2. Add **IndexTTS2 Emotion (Audio)** node
3. Provide speaker audio (for timbre) and emotion audio (for emotion)
4. Adjust `emo_alpha` to control emotion strength
5. Save with **IndexTTS2 Save Audio**

### Precise Emotion Control with Vector

1. Load model
2. Add **IndexTTS2 Emotion (Vector)** node
3. Set individual emotion values (e.g., `surprised: 0.45`, others: 0)
4. Generate and save audio

### User-Friendly Emotion Control with Text

1. Load model
2. Add **IndexTTS2 Emotion (Text)** node
3. Enable `use_emo_text` to extract emotion from text
4. Or provide separate `emo_text` for explicit emotion description
5. Set `emo_alpha` around 0.6 for natural results

## Tips

💡 **FP16 Mode**: Highly recommended for faster inference and lower VRAM usage with minimal quality loss

💡 **Emotion Alpha**: When using text-based emotion control, use lower `emo_alpha` values (0.6 or less) for more natural speech

💡 **Random Sampling**: Enabling `use_random` adds variety but may reduce voice cloning fidelity

💡 **Audio Format**: Reference audio should be clear, with minimal background noise

## Troubleshooting

### Model Not Found Error

Make sure the model is downloaded to the correct location:
```bash
ComfyUI/models/IndexTTS-2/config.yaml
ComfyUI/models/IndexTTS-2/[model files]
```

### Import Error

Ensure IndexTTS-2 is properly installed:
```bash
cd index-tts
uv sync --all-extras
```

### CUDA Out of Memory

Try enabling FP16 mode in the model loader or use a smaller batch size.

### Slow HuggingFace Downloads

Set mirror endpoint (for users in China):
```bash
export HF_ENDPOINT="https://hf-mirror.com"
```

## Resources

- 📄 [IndexTTS-2 Paper](https://arxiv.org/abs/2506.21619)
- 🎬 [Demo Page](https://index-tts.github.io/index-tts2.github.io/)
- 💻 [GitHub Repository](https://github.com/index-tts/index-tts)
- 🤗 [HuggingFace Model](https://huggingface.co/IndexTeam/IndexTTS-2)
- 🌐 [ModelScope Model](https://modelscope.cn/models/IndexTeam/IndexTTS-2)

## Citation

If you use IndexTTS-2 in your work, please cite:

```bibtex
@article{zhou2025indextts2,
  title={IndexTTS2: A Breakthrough in Emotionally Expressive and Duration-Controlled Auto-Regressive Zero-Shot Text-to-Speech},
  author={Siyi Zhou, Yiquan Zhou, Yi He, Xun Zhou, Jinchao Wang, Wei Deng, Jingchen Shu},
  journal={arXiv preprint arXiv:2506.21619},
  year={2025}
}
```

## License

This project follows the license of the original IndexTTS-2 project. For commercial usage, please contact: indexspeech@bilibili.com

## Acknowledgements

- [IndexTTS-2](https://github.com/index-tts/index-tts) - The amazing TTS model
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) - The powerful node-based UI
