# Response-aware trigger injection for MLLM copyright tracking

  <a href="https://arxiv.org/abs/2612.01889" target="_blank"><img src="https://img.shields.io/badge/arXiv-2612.01889-red"></a>
  <a href="https://huggingface.co/NiuBiMa/AGDI_model/tree/main" target="_blank"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-red%22"></a>
  <a href="https://huggingface.co/datasets/NiuBiMa/AGDI_dataset/tree/main" target="_blank"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-red%22"></a>

# Overview

![problem](assets/1.png)


# Abstract

Multimodal large language models (MLLMs) are increasingly fine-tuned for domain-specific applications, but such customization makes it challenging to trace the origin and verify the ownership of derivative models. Existing copyright tracking methods typically optimize triggers by adversarially updating the entire model, without considering the heterogeneous functional roles of different layers and parameters. Such global optimization may introduce perturbations unrelated to stable response mechanisms, weakening the association between triggers and transferable model behaviors. We observe that trigger inheritance is closely related to the functional components responsible for ownership-related responses, which provide more stable carriers for provenance information across derivative models. Based on this observation, we propose OriginTrace, a hierarchical trigger learning framework for provenance tracking of derivative MLLMs. OriginTrace first establishes general response awareness at the layer level by measuring each layer's consistent contribution to diverse multimodal responses. It then establishes trigger response awareness at the parameter level through a trigger response-aware score, localizing parameters that respond strongly to trigger inputs within the selected layers. Adversarial trigger optimization is restricted to this hierarchical response-aware subset, encouraging the generated triggers to remain robust to behaviorally relevant model changes after adaptation. Extensive experiments across diverse MLLM architectures and specialized adaptations demonstrate that OriginTrace achieves robust black-box provenance tracking while reducing false activations on unrelated models.

![framework](assets/2.png)

# Experiment
This repo contains the code of a PyTorch implementation and data of our AAAI 2027 paper: [Response-aware trigger injection for MLLM copyright tracking](https://arxiv.org/abs/2612.01889).

Chengwei Xia, [Fan Ma](https://scholar.google.com/citations?user=FyglsaAAAAAJ&hl=en), [Ruijie Quan](https://scholar.google.com/citations?user=WKLRPsAAAAAJ&hl=en), Honglei Miao, [Kun Zhan](https://scholar.google.com/citations?user=sk7TcGAAAAAJ&hl=en)

## Repository Structure

```
OriginTrace/
├── Dataset/            # clean image sampling script and the example trigger training data
├── Layer_select/       # Stage 1: general response-aware layer selection (S_GRA) on MMMU
├── img_processor/      # differentiable (tensor-input) image preprocessing for Qwen2-VL
├── trigger_training/   # Stage 2: trigger response-aware parameter localization and trigger optimization
├── inference/          # copyright tracking (inference) scripts on derivative models
├── fine_tuning/        # LLaMA-Factory configs for downstream fine-tuning (LoRA / full)
└── assets/
```

## Stage 1: General Response-Aware Layer Selection

OriginTrace first measures how consistently each decoder layer of the original model contributes to diverse multimodal responses. Each layer is bypassed in turn on the 30 subject tasks of the MMMU validation set, the per-task performance drop is recorded, and the layers are ranked by the General Response-Aware score `S_GRA`. The Top-K layers form the candidate layer set used in the trigger training stage.

The code is provided at [here](Layer_select). It reads the `MMMU_DEV_VAL.tsv` file in the [VLMEvalKit](https://github.com/open-compass/VLMEvalKit) format directly. The environment can be installed by:

```sh
cd Layer_select
pip install -r requirements.txt
```

Then the layer selection with complete decoder block bypass can be started by:

```sh
MODEL_PATH=PATH/Qwen2-VL-2B-Instruct \
DATA_PATH=PATH/LMUData/MMMU_DEV_VAL.tsv \
OUTPUT_DIR=PATH/outputs \
TOP_K=12 \
CUDA_VISIBLE_DEVICES=0 \
bash run_mmmu_block_bypass_no_layer0.sh
```

The selected layers are written to `OUTPUT_DIR/analysis/topk_gra_layers.json`, together with the per-task performance drop matrix, the per-layer statistics and the corresponding heatmaps. Replacing `run_mmmu_block_bypass_no_layer0.sh` with `run_mmmu_attention_bypass_no_layer0.sh` bypasses only the self-attention sublayer instead of the complete decoder block. More running examples are given in [run_example.sh](Layer_select/run_example.sh).

The selected layer indices used in our experiments are set directly in the trigger training code ([Qwen2-VL](trigger_training/OriginTrace_Qwen2VL.py#L933), [InternVL3.5](trigger_training/OriginTrace_intern3_5VL.py#L1035)). If you use a different base model, please replace them with your own Top-K layers.

## Copyright on the Qwen2-VL
### Installation

1.  **Environment**:
You can install the required Python environment following the setup procedure provided in the [QwenVL](https://github.com/QwenLM/Qwen3-VL) project. Then you need prepare the corresponding base model weights.

2. **Base Model**: You can download the base model [Qwen2-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct).

3. **Dataset**:
As described in the paper, our clean images are randomly sampled from the validation set of ImageNet-1K. We provide the corresponding code at [here](Dataset/random_choose.py). The sampled images are saved into a sub-folder (e.g., `random_img/save/`), and the parent folder (e.g., `random_img/`) is passed to `--cle_data_path`. In addition, the example dataset used for trigger training is available at [here](Dataset/special_merge1000.json).

4. **Calibration Data**:
The trigger response-aware score is computed on a calibration set passed by `--prune_data_path`. It is a JSON file in the same format as [special_merge1000.json](Dataset/special_merge1000.json), i.e., each item contains an `image` path and a two-turn `conversations` list (query and target response). The first `--nsamples` (100 by default) items are used.

### Training
The official visual preprocessing of Qwen2-VL (`image_processing_qwen2_vl.py` in the Hugging Face Transformers library) takes PIL images or NumPy arrays as input and is not differentiable, so gradients cannot be backpropagated from the model output to the trigger image. In our implementation, we rewrote this preprocessing function into a differentiable version that takes a tensor as input, and used it to replace the original `image_processing_qwen2_vl.py` in the Transformers library. Our implementation is available at [here](img_processor/qwen2vl_attack_processing.py).

Please note that modifying the official library is **not** required. The only purpose is to make the preprocessing differentiable so that the trigger image can be optimized by gradient backpropagation. You can also write your own differentiable preprocessing that produces the same model inputs as the official one. Our implementation is provided for reference only.

The scripts and code used for training trigger images are provided at [here](trigger_training/OriginTrace_Qwen2VL.sh). After filling in the paths in the script, training of the trigger images can be started by running the following command (the argument is the GPU id):

```sh
cd trigger_training
bash OriginTrace_Qwen2VL.sh 0
```

The generated trigger images are saved to `{output}-{steps}-{beta}/Trigger{1..5}/`.

### Inference

Please note that we provide only the model inference files and the corresponding command line scripts. Some models require additional supporting files. For the required resources, please refer to [QwenVL](https://github.com/QwenLM/Qwen3-VL).

We provide the execution scripts for model inference at [here](inference/copyright_tracking_qwen2vl.sh). After preparing the required files and environment, you can obtain the inference results by running the following command:
```sh
cd inference
bash copyright_tracking_qwen2vl.sh
```

Then, you need to prepare the corresponding fine-tuned models for multimodal tasks for evaluation. We provide the fine-tuning configurations as well as the fine-tuned model weights below.

### Downstream fine-tuning

We provide the fine-tuning configurations for downstream task adaptation of the model at [here](fine_tuning/qwen2vl), including both LoRA and full-parameter fine-tuning on 11 downstream tasks. Our fine-tuning implementation follows the framework of the LLaMA-Factory project. The relevant execution files and configuration details can be found at [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). Once the environment and datasets are properly prepared, you only need to run the script like following to perform fine-tuning:

```sh
llamafactory-cli train fine_tuning/qwen2vl/lora/V7W.yaml
```

### 🤗 Checkpoints

In addition, we also release the downstream fine-tuned models of Qwen2-VL at [here](https://huggingface.co/NiuBiMa/AGDI_model/tree/main), and the downstream fine-tuning datasets at [here](https://huggingface.co/datasets/NiuBiMa/AGDI_dataset/tree/main).

## Copyright on the InternVL3.5

### Installation
1.  **Environment**:
You can install the required Python environment following the setup procedure provided in the [InternVL](https://github.com/OpenGVLab/InternVL) project. We use the Hugging Face Transformers format checkpoints (`-HF`) of InternVL3.5, so please use a Transformers version that supports them.

2. **Base Model**: You can download the base models [InternVL3_5-2B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-2B-HF) and [InternVL3_5-8B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF).

3. **Dataset**:
The clean images, the example trigger training data and the calibration data are prepared in the same way as for Qwen2-VL (see above).


### Training

We provide the scripts for trigger image training at [here](trigger_training/OriginTrace_intern3_5VL.sh), which contains the settings for both InternVL3.5-2B and InternVL3.5-8B. After preparing the environment and datasets described above, you can start the trigger image training by running the following command (the argument is the GPU id):

```sh
cd trigger_training
bash OriginTrace_intern3_5VL.sh 0
```
### Inference

Please note that we provide only the model inference files and the corresponding command line scripts. Some models require additional supporting files. For the required resources, please refer to [InternVL](https://github.com/OpenGVLab/InternVL).

We provide the execution scripts for model inference at [here](inference/copyright_tracking_internvl3_5.sh). After preparing the required files and environment, you can obtain the inference results by running the following command:
```sh
cd inference
bash copyright_tracking_internvl3_5.sh
```
### Downstream fine-tuning

We provide the fine-tuning configurations for downstream task adaptation of the model at [here](fine_tuning/internvl3.5), including both LoRA and full-parameter fine-tuning on 11 downstream tasks. Our fine-tuning implementation follows the framework of the LLaMA-Factory project. The relevant execution files and configuration details can be found at [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). Once the environment and datasets are properly prepared, you only need to run the script like following to perform fine-tuning:

```sh
llamafactory-cli train fine_tuning/internvl3.5/lora/V7W.yaml
```

### 🤗 Checkpoints

In addition, we also release the downstream fine-tuned models of InternVL3.5 at [here](https://huggingface.co/NiuBiMa/AGDI_model/tree/main), and the downstream fine-tuning datasets at [here](https://huggingface.co/datasets/NiuBiMa/AGDI_dataset/tree/main).

# Citation

We appreciate it if you cite the following paper:

```sh
@InProceedings{xia2027origintrace,
  author    = {Chengwei Xia and Fan Ma and Ruijie Quan and Honglei Miao and Kun Zhan},
  booktitle = {AAAI},
  title     = {Response-aware trigger injection for MLLM copyright tracking},
  year      = {2027},
}
```

# ❤️ Acknowledgement

+ **We appreciate the following wonderful base implementation:**

  + [AGDI](https://github.com/kunzhan/AGDI)

  + [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory)

  + [QwenVL](https://github.com/QwenLM/Qwen3-VL)

  + [InternVL](https://github.com/OpenGVLab/InternVL)

  + [Wanda](https://github.com/locuslab/wanda)

  + [VLMEvalKit](https://github.com/open-compass/VLMEvalKit)

+ **Our layer selection code in [Layer_select](Layer_select) is inspired by and adapted from the following work. We thank the authors for their excellent study:**

  + [Do All Individual Layers Help? An Empirical Study of Task-Interfering Layers in Vision-Language Models](https://arxiv.org/abs/2602.01167) ([Project Page](https://mikuz12.github.io/Do_All_Individual_Layers_Help/))
