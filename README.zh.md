# OpenCLIP

[[论文]](https://arxiv.org/abs/2212.07143) [[引用说明]](#引用说明) [[CLIP Colab]](https://colab.research.google.com/github/mlfoundations/open_clip/blob/main/docs/Interacting_with_open_clip.ipynb) [[CoCa Colab]](https://colab.research.google.com/github/mlfoundations/open_clip/blob/main/docs/Interacting_with_open_coca.ipynb)
[![pypi](https://img.shields.io/pypi/v/open_clip_torch.svg)](https://pypi.python.org/pypi/open_clip_torch)

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>

> **版本说明**
>
> - **4.x** 为当前主线版本，在 `main` 分支开发。`4.2.1` 是 PyPI 上发布的首个 4.x 正式版；更早的 4.x 版本号仅为开发版本。
> - **3.x** 仍在 [`v3` 分支](https://github.com/mlfoundations/open_clip/tree/v3) 维护。如需继续使用 3.x，请运行 `pip install 'open_clip_torch<4'`。后续仅在必要时发布 3.3.x 维护版本。
> - **从 3.x 升级：** 预训练图像/文本推理接口预计保持兼容，但训练脚本与下游集成需要对照核查。请参阅 [迁移指南](https://github.com/mlfoundations/open_clip/blob/main/docs/MIGRATING_3_TO_4.md)。

欢迎来到 OpenAI [CLIP](https://arxiv.org/abs/2103.00020)（对比语言-图像预训练，Contrastive Language-Image Pre-training）的开源实现。OpenCLIP 同样包含语言-音频（[CLAP](https://arxiv.org/abs/2211.06687)）模型及相关生成式模型。

基于本代码库，我们在多种数据源与算力预算下训练了系列模型，涵盖从 [小规模实验](docs/LOW_ACC.md) 到大规模训练运行，包括在 [LAION-400M](https://arxiv.org/abs/2111.02114)、[LAION-2B](https://arxiv.org/abs/2210.08402) 和 [DataComp-1B](https://arxiv.org/abs/2304.14108) 等数据集上训练的模型。
我们在论文 [《对比语言-图像学习的可复现缩放定律》（Reproducible scaling laws for contrastive language-image learning）](https://arxiv.org/abs/2212.07143) 中对大量模型及其缩放特性进行了深入研究。
下表展示了我们训练的部分最佳模型及其在 ImageNet-1k 上的零样本（zero-shot）准确率，并附带 OpenAI 训练的 ViT-L 模型及其他前沿开源替代方案（均可直接通过 OpenCLIP 加载）。
完整的预训练模型清单详见 [此处](docs/PRETRAINED.md)，涵盖 38 个数据集的零样本评测结果见 [此处](docs/openclip_results.csv)。
此外，我们还提供了用于 [多标签零样本评测](docs/multilabel_zeroshot.md)（`scripts/multilabel_zeroshot.py`）和 [线性探针（linear probes）](docs/linear_probe.md)（`scripts/linear_probe.py`）的实验性辅助脚本。



| 模型 | 训练数据 | 分辨率 | 已训练样本数 | ImageNet 零样本准确率 |
| -------- | ------- | ------- | ------- | ------- |
| ConvNext-Base | LAION-2B | 256px | 13B | 71.5% |
| ConvNext-Large | LAION-2B | 320px | 29B | 76.9% |
| ConvNext-XXLarge | LAION-2B | 256px | 34B | 79.5% |
| ViT-B-32-256 | DataComp-1B | 256px | 34B | 72.8% |
| ViT-B-16 | DataComp-1B | 224px | 13B | 73.5% |
| ViT-L-14 | LAION-2B | 224px | 32B | 75.3% |
| ViT-H-14 | LAION-2B | 224px | 32B | 78.0% |
| ViT-L-14 | DataComp-1B | 224px | 13B | 79.2% |
| ViT-bigG-14 | LAION-2B | 224px | 34B | 80.1% |
| | | | | |
| ViT-L-14-quickgelu [(原始 CLIP)](https://arxiv.org/abs/2103.00020) | WIT | 224px | 13B | 75.5% |
| ViT-SO400M-14-SigLIP [(SigLIP)](https://arxiv.org/abs/2303.15343) | WebLI | 224px | 45B | 82.0% |
| ViT-L-14 [(DFN)](https://arxiv.org/abs/2309.17425) | DFN-2B | 224px | 39B | 82.2% |
| ViT-L-16-256 [(SigLIP2)](https://arxiv.org/abs/2502.14786) | WebLI（多语言） | 256px | 40B | 82.5% |
| ViT-SO400M-14-SigLIP-384 [(SigLIP)](https://arxiv.org/abs/2303.15343) | WebLI | 384px | 45B | 83.1% |
| ViT-H-14-quickgelu [(DFN)](https://arxiv.org/abs/2309.17425) | DFN-5B | 224px | 39B | 83.4% |
| PE-Core-L-14-336 [(PE)](https://arxiv.org/abs/2504.13181) | MetaCLIP-5.4B | 336px | 58B | 83.5% |
| ViT-SO400M-16-SigLIP2-384 [(SigLIP2)](https://arxiv.org/abs/2502.14786) | WebLI（多语言） | 384px | 40B | 84.1% |
| ViT-H-14-378-quickgelu [(DFN)](https://arxiv.org/abs/2309.17425) | DFN-5B | 378px | 44B | 84.4% |
| ViT-gopt-16-SigLIP2-384 [(SigLIP2)](https://arxiv.org/abs/2502.14786) | WebLI（多语言） | 384px | 40B | 85.0% |
| PE-Core-bigG-14-448 [(PE)](https://arxiv.org/abs/2504.13181) | MetaCLIP-5.4B | 448px | 86B | 85.4% |

包含更多模型专属细节的模型卡片可在 Hugging Face Hub 的 `open_clip` 库标签页查看：https://huggingface.co/models?library=open_clip 。

如果本仓库对您的研究有所帮助，欢迎[引用本项目](#引用说明)。
如果您有任何其他需求或建议，欢迎随时提交 Issue 或发送邮件与我们交流。

请注意，`src/open_clip/` 中的部分模型架构与分词器（tokenizer）代码改编自 OpenAI 官方 [CLIP 仓库](https://github.com/openai/CLIP)。

## 4.x 版本新特性

- **[CLAP 2 (NaFlex CLAP)](#音频-文本模型-clap-2)**：支持可变长度音频输入的全新预训练音频-文本模型
- **NaFlex CLIP**：支持可变分辨率与长宽比的图像编码器（timm `naflexvit`），结合 Token 预算批处理（`--use-naflex`、`naflex_*` 配置）
- **NaFlex GenLIP / GenLAP**：采用前缀语言模型注意力（prefix-LM attention）的生成式图像/音频字幕描述模型（`naflexgenlip_*`、`naflexgenlap_*` 训练配置，暂未发布预训练权重）
- **现代文本编码器（Modern text towers）**：支持 RoPE、SwiGLU/ReLU² 与 RMSNorm 选项（`moderntext-*` 配置）、逐批次变长文本输入以及 Hugging Face ModernBERT 编码器
- **MaMMUT 与 CoCa v2**：提供 MaMMUT（`mammut_*`、`mammut2_*`）及已发布的 LAION 权重，并修正了 CoCa 配置（`coca2_*`）
- **训练架构升级**：`TrainingTask` 封装、基于字典（dict-based）的批次格式、FSDP2（`--fsdp`）、`torch.compile` 策略以及按长度分桶（length bucketing）
- **更安全的检查点加载**：要求 PyTorch 2.6+，所有检查点加载均启用 `weights_only=True`，且 OpenAI 权重现改由 Hugging Face Hub 加载而非 JIT 归档文件

完整变更列表（包括破坏性变更及 `--precision` 等默认参数调整）请参阅 [迁移指南](https://github.com/mlfoundations/open_clip/blob/main/docs/MIGRATING_3_TO_4.md)。

## 方法原理

| ![CLIP](https://raw.githubusercontent.com/mlfoundations/open_clip/main/docs/CLIP.png) |
|:--:|
| 图片来源：https://github.com/openai/CLIP |

## 使用方法

OpenCLIP 要求 Python 3.9+ 与 PyTorch 2.6+。Python 3.14 与 3.15 已搭配 PyTorch 2.15 完成推理、零样本评测与编译训练验证。请根据您的 Python 版本与硬件环境安装匹配的 PyTorch 与 torchvision 版本。

```
pip install open_clip_torch
```

```python
import torch
from PIL import Image
import open_clip

model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
model.eval()  # model in train mode by default, impacts some models with BatchNorm or stochastic depth active
tokenizer = open_clip.get_tokenizer('ViT-B-32')

image = preprocess(Image.open("docs/CLIP.png")).unsqueeze(0)
text = tokenizer(["a diagram", "a dog", "a cat"])

with torch.no_grad(), torch.autocast("cuda"):
    image_features = model.encode_image(image)
    text_features = model.encode_text(text)
    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features /= text_features.norm(dim=-1, keepdim=True)

    text_probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)

print("Label probs:", text_probs)  # prints: [[1., 0., 0.]]
```

如果模型使用 `timm` 图像编码器（如 ConvNeXt、SigLIP、EVA 等），请确保已安装最新版 `timm`。若图像编码器报错 `'Unknown model'`，请先升级 `timm`。

如果模型使用 `transformers` 分词器，请确保已安装 `transformers`。

也可以运行这份交互式 [[CLIP Colab]](https://colab.research.google.com/github/mlfoundations/open_clip/blob/main/docs/Interacting_with_open_clip.ipynb)。

如需可视化 ViT 注意力图，请参阅 [此示例](docs/attention_maps.md)。

如需高效计算数十亿规模的嵌入向量，可使用内置 OpenCLIP 支持的 [clip-retrieval](https://github.com/rom1504/clip-retrieval)。

### 预训练模型

我们提供了简洁的模型接口，既可实例化预训练模型，也可创建未训练模型。
可使用以下代码查看所有可用的预训练模型。
更多预训练模型详情见 [此处](docs/PRETRAINED.md)。

```python
>>> import open_clip
>>> open_clip.list_pretrained()
```

您可以在 [此表格](docs/model_profile.csv) 中查看我们所支持模型的更多参数信息（如参数量、FLOPs 等）。

注意：许多既有检查点使用了原始 OpenAI 模型中的 QuickGELU 激活函数，但该激活函数在较新版 PyTorch 中的计算效率低于原生的 `torch.nn.GELU`。目前模型默认使用 `nn.GELU`，因此对于使用 QuickGELU 训练的预训练权重，您应当使用带有 `-quickgelu` 后缀的模型定义。这包括所有 OpenAI 官方权重（`pretrained='openai'`）：若使用不带 `-quickgelu` 的模型名（如 `ViT-B-32`）加载，系统会以 `nn.GELU` 构建模型并仅输出 `QuickGELU mismatch` 警告。您也可以使用不带 `-quickgelu` 的模型定义加载 QuickGELU 预训练权重，但这会导致准确率下降；而在较长轮次的微调训练中该差距通常会逐渐消失。
未来新训练的模型将统一采用 `nn.GELU`。

```python
# OpenAI weights were trained with QuickGELU; use the -quickgelu model name (or pass force_quick_gelu=True)
model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32-quickgelu', pretrained='openai')
```

### 加载模型

如下例所示，可使用 `open_clip.create_model_and_transforms` 加载模型。模型名称及对应的 `pretrained` 键名与 `open_clip.list_pretrained()` 的输出完全兼容。

`pretrained` 参数同样支持传入本地文件路径，例如 `/path/to/my/b32.pt`。
您也可以通过这种方式加载来自 Hugging Face 的检查点：下载 `open_clip_pytorch_model.bin` 文件（例如 [https://huggingface.co/laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K/tree/main](https://huggingface.co/laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K/blob/main/open_clip_pytorch_model.bin)），然后传入 `pretrained=/path/to/open_clip_pytorch_model.bin`。

```python
# pretrained also accepts local paths
model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='/path/to/my/b32.pt')
```

### 音频-文本模型 CLAP 2

CLAP 2（NaFlex CLAP）模型（[论文](https://arxiv.org/abs/2611.11592)，见 [引用说明](#引用说明)）可将可变长度音频与英文文本映射到统一的共享嵌入空间。全部五个模型均使用预训练标识 `laion_audio_xl_s1b`。有关基准测试、输入要求、批处理方式与预期用途，请参阅对应的模型卡片。

| 模型 | 模型卡片 | 参数量 | 嵌入维度 |
| ----- | ---------- | ------ | ------------- |
| `naflexclap_xxs` | [laion/clap2-xxs-audioxl-s1B](https://huggingface.co/laion/clap2-xxs-audioxl-s1B) | 27.3M | 224 |
| `naflexclap_xs` | [laion/clap2-xs-audioxl-s1B](https://huggingface.co/laion/clap2-xs-audioxl-s1B) | 48.3M | 320 |
| `naflexclap_small` | [laion/clap2-small-audioxl-s1B](https://huggingface.co/laion/clap2-small-audioxl-s1B) | 103.9M | 512 |
| `naflexclap_medium` | [laion/clap2-medium-audioxl-s1B](https://huggingface.co/laion/clap2-medium-audioxl-s1B) | 152.8M | 640 |
| `naflexclap_large` | [laion/clap2-large-audioxl-s1B](https://huggingface.co/laion/clap2-large-audioxl-s1B) | 340.1M | 960 |

```
pip install open_clip_torch soundfile
```

```python
import open_clip, soundfile, torch

model, _, preprocess = open_clip.create_model_and_transforms('naflexclap_small', pretrained='laion_audio_xl_s1b')
model.eval()
tokenizer = open_clip.get_tokenizer('naflexclap_small')

wav, sr = soundfile.read('applause.wav', dtype='float32', always_2d=True)  # (samples, channels), any sample rate
patches = preprocess()((torch.from_numpy(wav.T), sr))  # mono mix, resample to 32 kHz, log-mel patches
text = tokenizer(['people applauding', 'a door being slammed', 'a dog barking'])

with torch.inference_mode():
    audio_features = model.encode_audio({k: v[None] for k, v in patches.items()}, normalize=True)
    text_features = model.encode_text(text, normalize=True)
    text_probs = (model.logit_scale.exp() * audio_features @ text_features.T).softmax(dim=-1)

print('Label probs:', text_probs)
```

使用 HTSAT 或 Whisper 音频编码器的早期 CLAP 模型需要安装可选音频依赖：`pip install 'open_clip_torch[audio]'`。

## 在分类任务上微调

本仓库主要专注于训练 CLIP 模型。如需在 ImageNet 等下游分类任务上对*已训练好*的零样本模型进行微调，请参阅[我们的另一个仓库：WiSE-FT](https://github.com/mlfoundations/wise-ft)。[WiSE-FT 仓库](https://github.com/mlfoundations/wise-ft) 包含了我们关于[《零样本模型的鲁棒微调》（Robust Fine-tuning of Zero-shot Models）](https://arxiv.org/abs/2109.01903)一文的配套代码，提出了在分布偏移场景下仍能保持鲁棒性的零样本模型微调方法。

## 数据准备

如需将数据集下载为 `webdataset` 格式，推荐使用 [img2dataset](https://github.com/rom1504/img2dataset)。

### Conceptual Captions

请参阅 [cc3m img2dataset 示例](https://github.com/rom1504/img2dataset/blob/main/dataset_examples/cc3m.md)。

### YFCC 与其他数据集

除了通过上文提到的 CSV 文件指定训练数据外，本代码库还支持 [webdataset](https://github.com/webdataset/webdataset)，这也是针对更大规模数据集的推荐方案。其期望的数据格式为一系列 `.tar` 归档文件：每个 `.tar` 文件应为每条训练样本包含两个文件，一个为图像文件，另一个为对应的文本文件；两个文件需同名但扩展名不同（例如 `shard_001.tar` 中包含 `abc.jpg` 与 `abc.txt`）。关于 `webdataset` 的更多介绍请访问 [https://github.com/webdataset/webdataset](https://github.com/webdataset/webdataset)。我们在实践中通过 [tarp](https://github.com/webdataset/tarp) 创建每包 1,000 条数据样本的 `.tar` 文件。

您可以从 [Multimedia Commons](http://mmcommons.org/) 下载 YFCC 数据集。
与 OpenAI 类似，我们使用了 YFCC 的一个子集来复现上述准确率指标。
该子集包含的图像索引位于 [OpenAI CLIP 仓库](https://github.com/openai/CLIP/blob/main/data/yfcc100m.md)。


## 训练 CLIP

### 安装

建议先创建一个独立的 Python 虚拟环境：

```
python3 -m venv .env
source .env/bin/activate
pip install -U pip
```

随后通过 `pip install 'open_clip_torch[training]'` 安装支持训练功能的 OpenCLIP。

#### 开发环境安装

如果您希望修改代码并参与贡献，在创建虚拟环境后可克隆 open_clip 仓库并在仓库根目录运行 `make install`：

按照 https://pytorch.org/get-started/locally/ 指引安装对应版本的 PyTorch。

您也可以运行 `make install-training` 安装训练所需依赖。

#### 运行测试

先执行 `make install-test`，再执行 `make test` 即可运行测试集。

使用 `python -m pytest -x -s -v tests -k "training"` 可运行指定的测试用例。

针对特定 Git 修订版本或标签运行回归测试（regression tests）：
1. 生成测试基准数据
    ```sh
    python tests/util_test.py --model RN50 RN101 --save_model_list models.txt --git_revision 9d31b2ec4df6d8228f370ff20c8267ec6ba39383
    ```
    **_警告_：该命令会调用 git 并修改您的工作区，数据生成完成后会自动重置回当前状态！\
    在此期间请勿手动修改工作区文件。**

2. 运行回归测试
    ```sh
    OPEN_CLIP_TEST_REG_MODELS=models.txt python -m pytest -x -s -v -m regression_test
    ```

#### 工作流 Actions

`.github/workflows` 中使用的 GitHub Actions 已通过 `.github/workflows/actions.lock` 锁定到具体的 Commit。在新增或修改 `uses:` 行后，请在仓库根目录运行 `gh actions-lock` 并提交更新后的锁文件。这是一个 GitHub CLI 扩展，只需通过 `gh extension install github/gh-actions-lock` 安装一次即可。

### 单进程训练示例脚本：

```bash
python -m open_clip_train.main \
    --save-frequency 1 \
    --zeroshot-frequency 1 \
    --report-to tensorboard \
    --train-data="/path/to/train_data.csv"  \
    --val-data="/path/to/validation_data.csv"  \
    --csv-img-key filepath \
    --csv-caption-key title \
    --imagenet-val=/path/to/imagenet/root/val/ \
    --warmup 10000 \
    --batch-size=128 \
    --lr=1e-3 \
    --wd=0.1 \
    --epochs=30 \
    --workers=8 \
    --model RN50
```

注意：`imagenet-val` 应指向用于零样本评测的 ImageNet **验证集（validation set）** 路径，而非训练集！
如果您不希望在训练过程中执行 ImageNet 零样本评测，可以移除该参数。请注意 `val` 目录下应当按类别包含子目录；若尚未整理子目录，请使用 [该脚本](https://raw.githubusercontent.com/soumith/imagenetloader.torch/master/valprep.sh)。

### 微调学习率配置

在 `open_clip_train.main` 中可通过设置 `--text-lr`、`--image-lr`（`--visual-lr`）或 `--audio-lr` 为特定编码器塔（tower）覆盖基础学习率（需要同时传入正数的 `--lr`）。例如，`--lr 1e-4 --image-lr 1e-5` 会以全局学习率 `0.1` 倍的速率微调图像塔，而文本塔与共享参数使用 `1e-4`。各塔的学习率覆盖会折算到逐参数组的 `lr_scale`（即 `tower_lr / lr`）中，并与逐层学习率衰减（layer-wise decay）相乘叠加，因此预热（warmup）、余弦衰减以及 `const-cooldown`（含 `--lr-cooldown-end`）均会在各塔与各层之间按比例同步缩放。从优化器检查点恢复训练时，请保持相同的各塔学习率设置。

### torch.compile

训练流程支持通过 `--torchcompile` 启用 `torch.compile`。常见场景推荐使用 `--torchcompile-strategy task`：它会编译任务的训练/评测前向可调用对象，同时保持 `TrainingTask` 对象本身不被包裹，从而确保检查点保存、批次准备、评测与零样本辅助逻辑正常运作。若希望在 DDP 之前仅编译底层可训练模块以降低风险（尤其是需要配合 `GradScaler` 的 fp16 混合精度训练），请使用 `--torchcompile-strategy model`。最激进的单步路径则使用 `--torchcompile-strategy step`：它会将前向传播、损失计算、反向传播、可选梯度裁剪、优化器步进与 logit-scale 截断一并编译，但要求 `--accum-freq 1` 且使用不需要 `GradScaler` 的精度模式（如默认的 `amp_bf16` 或 `fp32`）。`--torchcompile-backend` 与 `--torchcompile-mode` 参数会透传给 `torch.compile`。

### 多卡及大规模分布式训练

本代码库已在高达 1024 张 A100 GPU 上经过充分实战验证，并提供多种分布式训练方案，原生支持 SLURM 集群。

随着训练设备数量的增加，logit 矩阵的空间复杂度也会上升。若采用朴素的全收集（all-gather）策略，空间复杂度为 `O(n^2)`；而若启用 `--gather-with-grad` 与 `--local-loss` 参数，空间复杂度可有效降至线性。该优化在数值上与朴素方法保持严格一一等价。

#### 训练轮次（Epochs）

针对大规模数据集（如 LAION-2B），建议将 `--train-num-samples` 设置为小于完整 Epoch 的数值（例如 `--train-num-samples 135646078`，即 1/16 个 Epoch），并配合 `--dataset-resampled` 进行有放回重采样。这样能够以更高频率保存检查点并更及时地执行评测。

#### 图像块随机丢弃（Patch Dropout）

<a href="https://arxiv.org/abs/2212.00794">近期研究</a> 表明，在训练期间随机丢弃二分之一至四分之三的视觉 Token，可在不损失精度的情况下实现高达 2–3 倍的训练加速。

您可以在视觉 Transformer 配置中通过 `patch_dropout` 键开启该设置。

在原论文中，作者还在训练末期关闭 Patch Dropout 进行了微调。您可以通过命令行参数 `--force-patch-dropout 0.` 实现这一点。

#### 多数据源混合训练

OpenCLIP 支持同时使用多个数据源，只需使用 `::` 分隔不同的数据路径即可。
例如，要在 CC12M 与 LAION 上联合训练，可使用 `--train-data "/data/cc12m/cc12m-train-{0000..2175}.tar::/data/LAION-400M/{0000..41455}.tar"`。
此类多源场景建议启用 `--dataset-resampled`。

默认情况下，模型从各数据源采样样本的期望次数与其数据源规模成正比。
例如，在一个规模为 400M 的数据源和一个规模为 10M 的数据源上训练时，前者样本被采样的期望概率是后者的 40 倍。

我们也支持通过 `--train-data-upsampling-factors` 参数为不同数据源设置差异化权重。
例如，在上述场景中使用 `--train-data-upsampling-factors=1::1` 等同于不使用该参数；而 `--train-data-upsampling-factors=1::2` 则会将第二个数据源上采样 2 倍。
如果希望以相同频率从所有数据源等概率采样，上采样因子应与各数据源的规模成反比。
例如，如果数据集 `A` 有 1000 个样本而数据集 `B` 有 100 个样本，可设置 `--train-data-upsampling-factors=0.001::0.01`（或等价地 `--train-data-upsampling-factors=1::10`）。

#### 单机多卡（Single-Node）

我们使用 `torchrun` 启动分布式任务。以下示例在单节点 4 张 GPU 上启动训练任务：

```bash
cd open_clip/src
torchrun --nproc_per_node 4 -m open_clip_train.main \
    --train-data '/data/cc12m/cc12m-train-{0000..2175}.tar' \
    --train-num-samples 10968539 \
    --dataset-type webdataset \
    --batch-size 320 \
    --precision amp \
    --workers 4 \
    --imagenet-val /data/imagenet/validation/
```

#### 多机多卡（Multi-Node）

对于每节点 4 张 GPU 的双机任务，请在两个节点上同时执行以下命令。
在每个节点上，将 `HOST_NODE_ADDR` 设置为相同的可达会合端点（例如 `node1.example.com:29400`），并将 `JOB_ID` 设置为本次运行的同一唯一 ID。

```bash
cd open_clip/src
torchrun --nnodes=2 --nproc-per-node=4 \
    --rdzv-backend=c10d \
    --rdzv-endpoint="$HOST_NODE_ADDR" \
    --rdzv-id="$JOB_ID" \
    -m open_clip_train.main \
    --train-data '/data/cc12m/cc12m-train-{0000..2175}.tar' \
    --train-num-samples 10968539 \
    --dataset-type webdataset \
    --batch-size 320 \
    --precision amp \
    --workers 4 \
    --imagenet-val /data/imagenet/validation/
```

#### SLURM 集群

在 SLURM 集群上启动可能是最简便的方式。以下脚本曾用于训练我们最大规模的模型：

```bash
#!/bin/bash -x
#SBATCH --nodes=32
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=6
#SBATCH --wait-all-nodes=1
#SBATCH --job-name=open_clip
#SBATCH --account=ACCOUNT_NAME
#SBATCH --partition PARTITION_NAME

eval "$(/path/to/conda/bin/conda shell.bash hook)" # init conda
conda activate open_clip
export CUDA_VISIBLE_DEVICES=0,1,2,3
export MASTER_PORT=12802

master_addr=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_ADDR=$master_addr

cd /shared/open_clip
export PYTHONPATH="$PYTHONPATH:$PWD/src"
srun --cpu_bind=v --accel-bind=gn python -u src/open_clip_train/main.py \
    --save-frequency 1 \
    --report-to tensorboard \
    --train-data="/data/LAION-400M/{0000..41455}.tar" \
    --warmup 2000 \
    --batch-size=256 \
    --epochs=32 \
    --workers=8 \
    --model ViT-B-32 \
    --name "ViT-B-32-Vanilla" \
    --seed 0 \
    --local-loss \
    --gather-with-grad
```

### 从检查点恢复训练：

```bash
python -m open_clip_train.main \
    --train-data="/path/to/train_data.csv" \
    --val-data="/path/to/validation_data.csv"  \
    --resume /path/to/checkpoints/epoch_K.pt
```

### 训练 CoCa：
通过在训练脚本中使用 `--model` 参数指定 CoCa 配置，即可训练 [CoCa](https://arxiv.org/abs/2205.01917) 模型。当前内置配置包括 `"coca_base"`、`"coca_ViT-B-32"` 以及 `"coca_roberta-ViT-B-32"`（使用 RoBERTa 作为文本编码器）。CoCa 配置与 CLIP 配置的不同之处在于额外包含一个 `"multimodal_cfg"` 组件，用于指定多模态文本解码器的参数。以下为 `coca_ViT-B-32` 配置示例：
```json
"multimodal_cfg": {
	"context_length": 76,
	"vocab_size": 49408,
	"width": 512,
	"heads": 8,
	"layers": 12,
	"latent_dim": 512,
	"attn_pooler_heads": 8
}
```
感谢 [lucidrains](https://github.com/lucidrains) 贡献了[初始代码](https://github.com/lucidrains/CoCa-pytorch)、[gpucce](https://github.com/gpucce) 将其适配至 open_clip，以及 [iejMac](https://github.com/iejMac) 完成模型训练。

### 使用 CoCa 生成文本

```python
import open_clip
import torch
from PIL import Image

model, _, transform = open_clip.create_model_and_transforms(
  model_name="coca_ViT-L-14",
  pretrained="mscoco_finetuned_laion2B-s13B-b90k"
)

im = Image.open("cat.jpg").convert("RGB")
im = transform(im).unsqueeze(0)

with torch.no_grad(), torch.cuda.amp.autocast():
  generated = model.generate(im)

print(open_clip.decode(generated[0]).split("<end_of_text>")[0].replace("<start_of_text>", ""))
```

亦可查看这份 [[CoCa Colab]](https://colab.research.google.com/github/mlfoundations/open_clip/blob/main/docs/Interacting_with_open_coca.ipynb)。

### 微调 CoCa

要在 MSCOCO 上微调 CoCa，首先需要构建数据集，可以采用 `csvdataset` 格式；最简便的方式或许是利用 [CLIP_benchmark](https://github.com/LAION-AI/CLIP_benchmark)（其底层依赖同样可单独使用的 [pycocotools](https://github.com/cocodataset/cocoapi)）。

```python
from clip_benchmark.datasets.builder import build_dataset
import pandas as pd
import os

root_path = "path/to/data/dir" # set this to smth meaningful
ds = build_dataset("mscoco_captions", root=root_path, split="train", task="captioning") # this downloads the dataset if it is not there already
coco = ds.coco
imgs = coco.loadImgs(coco.getImgIds())
future_df = {"filepath":[], "title":[]}
for img in imgs:
    caps = coco.imgToAnns[img["id"]]
    for cap in caps:
        future_df["filepath"].append(os.path.join(ds.root, img["file_name"]))
        future_df["title"].append(cap["caption"])
pd.DataFrame.from_dict(future_df).to_csv(
  os.path.join(root_path, "train2014.csv"), index=False, sep="\t"
)
```
运行后将生成可用于在 open_clip 中微调 CoCa 的 CSV 数据集：
```bash
python -m open_clip_train.main \
    --dataset-type "csv" \
    --train-data "path/to/data/dir/train2014.csv" \
    --warmup 1000 \
    --batch-size 128 \
    --lr 1e-5 \
    --wd 0.1 \
    --epochs 1 \
    --workers 3 \
    --model "coca_ViT-L-14" \
    --pretrained laion2b_s13b_b90k \
    --report-to "wandb" \
    --coca-contrastive-loss-weight 0 \
    --coca-caption-loss-weight 1 \
    --log-every-n-steps 100
```

上述损失权重配置会在微调期间启用文本描述生成目标（captioning objective）并禁用对比学习目标（contrastive objective）：

```bash
--coca-contrastive-loss-weight 0
--coca-caption-loss-weight 1
```

### 使用预训练语言模型作为文本编码器进行训练：

如果您希望为 CLIP 更换不同的预训练语言模型作为文本编码器，可以使用 `src/open_clip/model_configs` 中的某个 Hugging Face 模型配置，并分别通过 `--model` 与 `--hf-tokenizer-name` 参数传入对应模型及分词器。目前官方配置支持 RoBERTa（`test-roberta` 配置），不过添加新模型非常简便。您还可以使用 `--lock-text-unlocked-layers` 参数控制从末尾起保留多少层不冻结。以下示例演示了使用解冻最后 10 层的 RoBERTa 语言模型训练 CLIP 的命令：
```bash
python -m open_clip_train.main \
         --train-data="pipe:aws s3 cp s3://s-mas/cc3m/{00000..00329}.tar -" \
         --train-num-samples 3000000 \
         --val-data="pipe:aws s3 cp s3://s-mas/cc3m/{00330..00331}.tar -" \
         --val-num-samples 10000 \
         --dataset-type webdataset \
         --batch-size 256 \
         --warmup 2000 \
         --epochs 10 \
         --lr 5e-4 \
         --precision amp \
         --workers 6 \
         --model "roberta-ViT-B-32" \
         --lock-text \
         --lock-text-unlocked-layers 10 \
         --name "10_unfrozen" \
         --report-to "tensorboard" \
```

### 损失与收敛曲线

在 8 卡 GPU 机器上运行上述命令，应当能得到如下所示的 Conceptual Captions 训练曲线：

![CLIP 零样本训练曲线](https://raw.githubusercontent.com/mlfoundations/open_clip/main/docs/clip_zeroshot.png)

Conceptual Captions 上的更详细曲线详见 [/docs/clip_conceptual_captions.md](/docs/clip_conceptual_captions.md)。

在 YFCC 上训练 RN50 时也采用与上述相同的超参数，仅将 `lr=5e-4` 且 `epochs=32`。

请注意，如需使用其他骨干模型（如 `ViT-B/32`、`RN50x4`、`RN50x16` 或 `ViT-B/16`），请通过 `--model RN50x4` 等参数指定。

### 日志记录

如需使用 TensorBoard 查看日志，请运行：
```bash
tensorboard --logdir=logs/tensorboard/ --port=7777
```

若使用 Weights & Biases (`wandb`) 记录日志，建议查看 `step` 变量而非 `Step`，因为早期版本代码中对 `Step` 的设置存在问题。
对于在 https://github.com/mlfoundations/open_clip/pull/613 之前训练的早期模型运行记录，请忽略 `Step` 变量。
在该 PR 之后的新运行记录中，这两个变量的含义完全一致。

## 模型评测 / 零样本评测

如需在 40 个数据集上进行系统性评测，推荐使用 https://github.com/LAION-AI/CLIP_benchmark#how-to-use 。

### 评测本地检查点：

```bash
python -m open_clip_train.main \
    --val-data="/path/to/validation_data.csv"  \
    --model RN101 \
    --pretrained /path/to/checkpoints/epoch_K.pt
```

### 在 ImageNet 零样本预测任务上评测托管的预训练检查点：

```bash
python -m open_clip_train.main \
    --imagenet-val /path/to/imagenet/validation \
    --model ViT-B-32-quickgelu \
    --pretrained laion400m_e32
```

### 在零样本音频分类任务上评测 CLAP 音频模型：

零样本音频评测使用 Hugging Face 音频分类数据集。在运行下列示例前请先安装可选音频依赖（针对本地音频目录请使用 `datasets[audio]`，`datasets` 会通过 TorchCodec 对音频进行解码）：

```bash
pip install datasets soundfile
```

ESC-50 数据集：

```bash
python -m open_clip_train.main \
    --model CLAP-HTSAT-tiny-Roberta-base-fused \
    --pretrained laion \
    --audio-zeroshot-dataset ashraq/esc50 \
    --audio-zeroshot-split train \
    --batch-size 64 \
    --workers 4 \
    --device cuda \
    --zeroshot-frequency 1
```

UrbanSound8K 数据集：

```bash
python -m open_clip_train.main \
    --model CLAP-HTSAT-tiny-Roberta-base-fused \
    --pretrained laion \
    --audio-zeroshot-dataset mteb/urbansound8K \
    --audio-zeroshot-split train \
    --audio-zeroshot-target-key classID \
    --audio-zeroshot-class-key class \
    --batch-size 64 \
    --workers 4 \
    --device cuda \
    --zeroshot-frequency 1
```

### 模型蒸馏（Model distillation）

您可以通过 `--distill-model` 与 `--distill-pretrained` 指定希望蒸馏的教师模型，从而基于预训练模型进行知识蒸馏。
例如，从 OpenAI ViT-L/14 进行蒸馏可使用 `--distill-model ViT-L-14 --distill-pretrained openai`。
当启用 `--accum-freq k` 时，默认训练器会对每个微批次（microbatch）运行一次冻结的教师模型，并复用其特征在有效大批次上计算蒸馏损失。

### 梯度累积（Gradient accumulation）

使用 `--accum-freq k` 可以模拟更大的训练批次大小。如果单卡的批次大小 `--batch-size` 为 `m`，那么实际有效总批次大小将为 `k * m * num_gpus`。

将 `--accum-freq` 从默认值 1 调大时，每秒处理样本数（samples/s）会大致保持恒定（批次翻倍，每批次耗时也随之翻倍）。建议在增大 `--accum-freq` 之前，先结合使用 `--grad-checkpointing --local-loss --gather-with-grad` 等特性来降低显存占用。`--accum-freq` 也可以与上述特性叠加使用。

此时每条样本不再只做 1 次前向传播，而是会执行 2 次前向传播；不过首次前向传播是在 `torch.no_grad` 下完成的。

这会额外占用一定的 GPU 显存 —— 所有 `m` 个微批次的特征与数据都需要保存在内存中。

同时损失计算也会执行 `m` 次，而非通常的 1 次。

更多原理与细节请参阅 Cui 等人论文 (https://arxiv.org/abs/2112.09331) 或 Pham 等人论文 (https://arxiv.org/abs/2111.10050)。

### Int8 量化推理支持

我们已通过 bitsandbytes 的 `Linear8bitLt`（即 LLM.int8() 线性层）为 Int8 推理提供测试版（beta）支持。默认仅对 MLP 线性层（`c_fc`/`c_proj`）进行量化；注意力模块中合并的 QKV 投影并非独立的 `nn.Linear` 子模块，目前尚未覆盖（参见 `src/open_clip/utils.py` 中的 TODO 注释）。

```python
from functools import partial
import bitsandbytes as bnb
import open_clip

model, _, preprocess = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k')
model = model.half()

int8_linear_layer = partial(bnb.nn.Linear8bitLt, has_fp16_weights=False)
int8_model = open_clip.utils.replace_linear(model, int8_linear_layer, include_modules=['c_fc', 'c_proj']).cuda()
open_clip.utils.convert_int8_model_to_inference_mode(int8_model)  # stamps the dtype bookkeeping the model needs post-quantization
```

**实测准确率 / 速度（非估算值）：** 在 ViT-B-32-quickgelu（`openai` 权重）上，CIFAR-10 零样本分类准确率为 88.76%（fp16）对比 88.83%（int8）——即 **+0.07 个百分点**差异，意味着在无微调的情况下仅对 MLP 层做后训练量化几乎没有精度损失。这是一项单模板、单数据集、单模型的实测结果，并非全面基准评测，但结果真实且可复现（见教程 Notebook）。运行速度在 Int8 下反而略微**更慢**（批次 128 下 53.9ms 对比 56.9ms，约慢 5.6%）——在这一模型规模上，每次前向传播所需的 Int8 量化/反量化额外 Kernel 启动开销超过了 Tensor Core 原始吞吐优势，因为 `Linear8bitLt` 主要是为规模远大于 CLIP Transformer 模块的数十亿参数大模型设计的。该特性的实际收益主要在于**显存占用**（被量化的层权重张量体积约减少一半），而非速度或精度。

**保存与加载量化模型：** `replace_linear` 会就地将 `nn.Linear` 子模块替换为 bitsandbytes 层，因此从量化模型导出的 `state_dict` 只能重新加载到同样已完成层替换的模型架构中——构建模型后先执行 `replace_linear`，再 `torch.save(int8_model.state_dict(), path)`；加载时同样先重建模型架构，依次执行 `replace_linear` + `convert_int8_model_to_inference_mode`，然后再调用 `load_state_dict`。图像预处理变换与分词器完全不受量化影响——它们仅取决于 `model_name`，直接照常通过 `create_model_and_transforms`/`get_tokenizer` 创建即可。可运行示例请参阅教程 Notebook。

**旧版 `SwitchBackLinear`/triton 训练路径：** 本教程早期版本曾介绍的 `--use-bnb-linear SwitchBackLinearGlobal` / `SwitchBackLinearGlobalMemEfficient` 训练路径及 `bitsandbytes.nn.triton_based_modules` 中基于 Triton 的类，在当今全新安装的环境中已实质上无法使用：那些内核当年针对编写的 `triton==2.0.0.post1` 已从 PyPI 彻底下架，所有当前可安装的 Triton 版本均已移除/重组 `triton.language.libdevice`，且 `bitsandbytes>=0.50` 直接删除了 `triton_based_modules`。如果遇到 `AttributeError: module 'triton.language' has no attribute 'libdevice'` 报错，正是这一原因所致——通过锁定旧版本号已无法解决。推理场景请使用上文的 `Linear8bitLt`。目前文档中尚无针对*训练阶段* SwitchBack 加速路径的等价替代方案。

训练阶段的方案详情请参阅教程 https://github.com/mlfoundations/open_clip/blob/main/tutorials/int8_tutorial.ipynb 以及原始 SwitchBack [论文](https://arxiv.org/abs/2304.13013)（据论文数据，在 CLIP ViT-Huge 上相对 bf16 仅带来 0.1 个百分点的精度代价 —— 与上文实测的纯推理后训练量化处于完全不同的场景）。

### 远程加载与断点续训支持

您随时可以直接从远程文件（例如 S3 存储桶中的文件）恢复训练，只需设置 `--resume s3://<path-to-checkpoint>` 即可。
该功能兼容 `fsspec` 所支持的任意文件系统。

您也可以在训练 `open_clip` 模型的同时持续将检查点同步备份至 S3，这有助于规避本地文件系统较慢的瓶颈。

假设您的计算节点拥有本地 SSD 目录 `/scratch` 以及 S3 存储桶 `s3://<path-to-bucket>`。

此时只需设置 `--logs /scratch` 和 `--remote-sync s3://<path-to-bucket>`，后台进程便会自动将 `/scratch/<run-name>` 同步至 `s3://<path-to-bucket>/<run-name>`。每次同步完成后，后台进程会休眠 `--remote-sync-frequency` 秒（默认为 5 分钟）。

此外，我们也实验性地支持同步至除 S3 之外的其他远程文件系统，只需指定 `--remote-sync-protocol fsspec` 即可。不过目前该方式速度非常慢，尚不建议使用。

同时，如果您希望在使用远程同步特性时避免本地堆积过多检查点，可添加 `--delete-previous-checkpoint` 参数，在保存新检查点后自动删除上一个本地检查点。

注意：将该特性与 `--resume latest` 搭配使用时有几点注意事项：首先，不支持与 `--save-most-recent` 同时使用；其次，目前仅支持 `s3`；最后，由于同步在后台异步执行，最新的检查点在任务退出时可能尚未完全同步至远端。

### 推送模型至 Hugging Face Hub

`open_clip.push_to_hf_hub` 模块提供了将模型权重及配置文件推送至 Hugging Face Hub 的辅助工具。

可通过命令行直接运行，例如：
`python -m open_clip.push_to_hf_hub --model convnext_large_d_320 --pretrained /train/checkpoints/epoch_12.pt --repo-id laion/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft`



## 致谢

我们衷心感谢 Gauss Centre for Supercomputing e.V. (www.gauss-centre.eu) 对本工作部分研究提供的资助，通过约翰·冯·诺伊曼计算研究所（NIC）在 Jülich 超级计算中心（JSC）的 GCS 超级计算机 JUWELS Booster 上提供了宝贵的计算机时。

## 核心团队

本仓库当前的研发工作由 [Ross Wightman](https://rwightman.com/)、[Romain Beaumont](https://github.com/rom1504)、[Cade Gordon](http://cadegordon.io/) 与 [Vaishaal Shankar](http://vaishaal.com/) 主导。

本仓库最初由来自华盛顿大学（UW）、Google、斯坦福大学、Amazon、哥伦比亚大学及加州大学伯克利分校（UC Berkeley）的研究人员共同创建：

[Gabriel Ilharco*](http://gabrielilharco.com/)、[Mitchell Wortsman*](https://mitchellnw.github.io/)、[Nicholas Carlini](https://nicholas.carlini.com/)、[Rohan Taori](https://www.rohantaori.com/)、[Achal Dave](http://www.achaldave.com/)、[Vaishaal Shankar](http://vaishaal.com/)、[John Miller](https://people.eecs.berkeley.edu/~miller_john/)、[Hongseok Namkoong](https://hsnamkoong.github.io/)、[Hannaneh Hajishirzi](https://homes.cs.washington.edu/~hannaneh/)、[Ali Farhadi](https://homes.cs.washington.edu/~ali/)、[Ludwig Schmidt](https://people.csail.mit.edu/ludwigs/)

特别感谢 [Jong Wook Kim](https://jongwook.kim/) 与 [Alec Radford](https://github.com/Newmu) 在复现 CLIP 过程中提供的宝贵帮助！

## 引用说明

如果本仓库对您的研究工作有所帮助，请考虑引用以下文献：
```bibtex
@software{ilharco_gabriel_2021_5143773,
  author       = {Ilharco, Gabriel and
                  Wortsman, Mitchell and
                  Wightman, Ross and
                  Gordon, Cade and
                  Carlini, Nicholas and
                  Taori, Rohan and
                  Dave, Achal and
                  Shankar, Vaishaal and
                  Namkoong, Hongseok and
                  Miller, John and
                  Hajishirzi, Hannaneh and
                  Farhadi, Ali and
                  Schmidt, Ludwig},
  title        = {OpenCLIP},
  month        = jul,
  year         = 2021,
  note         = {If you use this software, please cite it as below.},
  publisher    = {Zenodo},
  version      = {0.1},
  doi          = {10.5281/zenodo.5143773},
  url          = {https://doi.org/10.5281/zenodo.5143773}
}
```

```bibtex
@inproceedings{cherti2023reproducible,
  title={Reproducible scaling laws for contrastive language-image learning},
  author={Cherti, Mehdi and Beaumont, Romain and Wightman, Ross and Wortsman, Mitchell and Ilharco, Gabriel and Gordon, Cade and Schuhmann, Christoph and Schmidt, Ludwig and Jitsev, Jenia},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={2818--2829},
  year={2023}
}
```

```bibtex
@inproceedings{Radford2021LearningTV,
  title={Learning Transferable Visual Models From Natural Language Supervision},
  author={Alec Radford and Jong Wook Kim and Chris Hallacy and A. Ramesh and Gabriel Goh and Sandhini Agarwal and Girish Sastry and Amanda Askell and Pamela Mishkin and Jack Clark and Gretchen Krueger and Ilya Sutskever},
  booktitle={ICML},
  year={2021}
}
```

```bibtex
@inproceedings{schuhmann2022laionb,
  title={{LAION}-5B: An open large-scale dataset for training next generation image-text models},
  author={Christoph Schuhmann and
          Romain Beaumont and
          Richard Vencu and
          Cade W Gordon and
          Ross Wightman and
          Mehdi Cherti and
          Theo Coombes and
          Aarush Katta and
          Clayton Mullis and
          Mitchell Wortsman and
          Patrick Schramowski and
          Srivatsa R Kundurthy and
          Katherine Crowson and
          Ludwig Schmidt and
          Robert Kaczmarczyk and
          Jenia Jitsev},
  booktitle={Thirty-sixth Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
  year={2022},
  url={https://openreview.net/forum?id=M3Y74vmsMcY}
}
```

```bibtex
@misc{wijngaard2026laionaudioxlwebscalecorpusscaling,
  title={LAION-Audio-XL: A Web-Scale Corpus and Scaling Studies for Contrastive Language-Audio Pretraining},
  author={Gijs Wijngaard and Felix Förster and Ross Wightman and Marianna Nezhurina and Christoph Schuhmann and Jenia Jitsev and A. Sophia Koepke},
  year={2026},
  eprint={2611.11592},
  archivePrefix={arXiv},
  primaryClass={cs.SD},
  url={https://arxiv.org/abs/2611.11592},
}
```

[![DOI](https://zenodo.org/badge/390536799.svg)](https://zenodo.org/badge/latestdoi/390536799)

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月18日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
