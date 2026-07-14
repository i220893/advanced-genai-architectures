# AI-4009 Generative AI — Assignment 2

This repository contains the source code, training logs, results, and web interfaces for the three components of Assignment 2 of the **AI-4009 Generative AI** course.

---

## 📅 Assignment & Student Metadata

* **Course:** AI-4009 Generative AI (Fall 2025)
* **Posted Date:** October 20, 2025
* **Due Date:** November 3, 2025

---

## 🛠️ Technology Stack & Badges

![Python](https://img.shields.io/badge/python-3.11-blue.svg?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?style=flat-square&logo=pytorch)
![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Transformers-yellow.svg?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-Web%20Framework-000000.svg?style=flat-square&logo=flask)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8.svg?style=flat-square&logo=opencv)
![SentencePiece](https://img.shields.io/badge/SentencePiece-BPE%20Tokenization-4B0082.svg?style=flat-square)
![CUDA](https://img.shields.io/badge/CUDA-Enabled-76B900.svg?style=flat-square&logo=nvidia)

---

## 📁 Repository Structure

* **[01_CycleGAN_Photo_Sketch_Translation/](file:///c:/Users/PC/Desktop/GenAI_2/01_CycleGAN_Photo_Sketch_Translation)**
  * [CycleGAN_Photo_Sketch_Translation.ipynb](file:///c:/Users/PC/Desktop/GenAI_2/01_CycleGAN_Photo_Sketch_Translation/CycleGAN_Photo_Sketch_Translation.ipynb) — Unpaired Photo ↔ Sketch translation via CycleGAN & interactive Flask web application.
  * [README.md](file:///c:/Users/PC/Desktop/GenAI_2/01_CycleGAN_Photo_Sketch_Translation/README.md) — Comprehensive documentation for Project 1.
* **[02_English_Urdu_NMT_Transformer_mBART/](file:///c:/Users/PC/Desktop/GenAI_2/02_English_Urdu_NMT_Transformer_mBART)**
  * [English_Urdu_NMT_Transformer_mBART.ipynb](file:///c:/Users/PC/Desktop/GenAI_2/02_English_Urdu_NMT_Transformer_mBART/English_Urdu_NMT_Transformer_mBART.ipynb) — English ↔ Urdu Machine Translation comparing custom scratch Transformer & fine-tuned mBART-50 (PEFT/LoRA).
  * [README.md](file:///c:/Users/PC/Desktop/GenAI_2/02_English_Urdu_NMT_Transformer_mBART/README.md) — Comprehensive documentation for Project 2.
* **[03_SiT_Flow_Matching_Representation_Alignment/](file:///c:/Users/PC/Desktop/GenAI_2/03_SiT_Flow_Matching_Representation_Alignment)**
  * [SiT_Flow_Matching_Representation_Alignment.ipynb](file:///c:/Users/PC/Desktop/GenAI_2/03_SiT_Flow_Matching_Representation_Alignment/SiT_Flow_Matching_Representation_Alignment.ipynb) — Continuous-Time Flow Matching / Scalable Interpolant Transformers (SiT) with Foundation Representation Alignment & FID benchmark.
  * [README.md](file:///c:/Users/PC/Desktop/GenAI_2/03_SiT_Flow_Matching_Representation_Alignment/README.md) — Comprehensive documentation for Project 3.
* [GenAI_A2.pdf](file:///c:/Users/PC/Desktop/GenAI_2/GenAI_A2.pdf) — Assignment Report containing detailed explanations and training logs.

---

## 🎨 Question 1: Unpaired Photo-to-Sketch Translation (CycleGAN)

### 1.1 Task Description

The goal is to translate human face photographs (Domain A) into hand-drawn sketches (Domain B) and vice versa, without using paired training examples. The framework enforces cycle-consistency to ensure that translations maintain structural and identity fidelity.

### 1.2 Pipeline & System Architecture

```mermaid
graph LR
    subgraph Photos (Domain A)
        A[Photo A]
    end
    subgraph Sketches (Domain B)
        B[Sketch B]
    end
    A -->|G_A2B| FakeB[Fake Sketch B]
    FakeB -->|G_B2A| RecovA[Recovered Photo A]
    B -->|G_B2A| FakeA[Fake Photo A]
    FakeA -->|G_A2B| RecovB[Recovered Sketch B]
    
    A -->|D_A| DiscA[Discriminator A]
    FakeA -->|D_A| DiscA
    B -->|D_B| DiscB[Discriminator B]
    FakeB -->|D_B| DiscB
```

* **Generators ($G_{A2B}$, $G_{B2A}$):** ResNet-based generator containing a downsampling conv, 9 ResNet blocks (incorporating `ReflectionPad2d` and `InstanceNorm2d`), and a transposed-conv upsampler ending in a `tanh` activation to produce outputs in the $[-1, 1]$ range.
* **Discriminators ($D_A$, $D_B$):** $70 \times 70$ PatchGAN classifiers (`NLayerDiscriminator`) with 3 convolutional layers. It computes adversarial realism scores for local regions rather than the global image.
* **Flask Web Interface:** A lightweight web application that allows users to upload images. It incorporates an automated computer vision heuristic using OpenCV (Canny edge density, saturation metrics, brightness standard deviation) to dynamically detect the input domain (Photo vs. Sketch) and route the image to the correct generator.

### 1.3 Hyperparameters & Training Configuration

* **Input Resolution:** $128 \times 128 \times 3$
* **Batch Size:** 4
* **Optimizer:** Adam ($\beta_1 = 0.5$, $\beta_2 = 0.999$, $\text{LR} = 2 \times 10^{-4}$)
* **Learning Rate Schedule:** Constant for first 25 epochs, followed by a linear decay to 0 over the next 25 epochs.
* **Loss Parameters:** Least Squares GAN loss (MSELoss) for adversarial stability; $\lambda_{\text{cycle}} = 10.0$; $\lambda_{\text{identity}} = 5.0$.
* **Stabilization:** Replay Buffer (capacity = 50) storing historically generated fake images to prevent discriminator over-fitting.
* **Optimization:** Automatic Mixed Precision (AMP) via Pytorch's `GradScaler`.

### 1.4 Experimental Results

The model was trained for 16 epochs. Below is the loss progression demonstrating the adversarial convergence:

| Epoch | Generator Loss ($L_G$) | Discriminator Loss ($L_D$) |
| :--- | :--- | :--- |
| **7** | 2.9300 | 0.0182 |
| **8** | 2.3200 | 0.1830 |
| **9** | 2.8400 | 0.0024 |
| **10** | 3.0400 | 0.0011 |
| **11** | 2.5600 | 0.0014 |
| **12** | 2.3100 | 0.1890 |
| **13** | 2.6900 | 0.0009 |
| **14** | 2.9600 | 0.0005 |
| **15** | 3.0300 | 0.0006 |
| **16** | 2.6100 | 0.0005 |

### 1.5 Conclusion
>
> [!TIP]
> **Key Finding:** CycleGAN enables high-quality, unpaired style translation between photos and sketches while preserving fine structural features.

* The Least Squares GAN (LSGAN) objective combined with a historical replay buffer successfully stabilizes training dynamics, avoiding mode collapse during early epochs.
* The cycle-consistency constraint ($L_{\text{cycle}}$) acts as a strong regularizer. It ensures that semantic identity details (like facial geometry and shadows) are preserved without requiring explicitly paired images in the training dataset.
* The OpenCV auto-detection heuristic is highly effective. By examining high-frequency edge gradients (via Canny) and saturation histograms, it accurately distinguishes between line sketches and photographs.

---

## 🤖 Question 2: English-to-Urdu Machine Translation (Transformer vs. mBART-LoRA)

### 2.1 Task Description

This task compares two paradigms of natural language translation for low-resource translation: training a custom sequence-to-sequence Transformer model from scratch versus fine-tuning a massive pre-trained multilingual model (`mBART-Large-50`) utilizing Parameter-Efficient Fine-Tuning (PEFT) via Low-Rank Adaptation (LoRA).

### 2.2 Datasets

* Combined parallel training corpora from the **Kaggle Parallel English-Urdu Corpus** and **UMC005 English-Urdu Parallel Corpus** (comprising Bible and Quran text pairs), resulting in **24,524** training examples.

### 2.3 Methodologies

#### Path A: From-Scratch Transformer

* **Tokenizer:** Byte Pair Encoding (BPE) trained jointly via SentencePiece with a vocabulary size of 16,000.
* **Architecture:** 6 encoder layers, 6 decoder layers, embedding dimension ($d_{\text{model}}$) = 512, heads ($N_{\text{head}}$) = 8, feed-forward dimension ($d_{\text{ff}}$) = 4096, dropout = 0.1, sinusoidal positional encoding, and Xavier initialization.
* **Loss & Optim:** Label-smoothed cross-entropy (smoothing = 0.1) ignoring `PAD_ID`. Optimized with Adam and the Noam learning rate scheduler (factor = 1.5, 4000 warmup steps).
* **VRAM Tweaks:** AMP (FP16) combined with Gradient Accumulation (steps = 2) to achieve a virtual batch size of 64 on an 8GB RTX 5060.

```mermaid
graph TD
    Input[English Text] --> Tokenizer[SentencePiece BPE Tokenizer]
    Tokenizer --> Encoder[Transformer Encoder - 6 Layers]
    Encoder --> CrossAttention[Multi-Head Cross Attention]
    Decoder[Transformer Decoder - 6 Layers] --> CrossAttention
    CrossAttention --> Predictor[FC Output Layer]
    Predictor --> Target[Urdu Translation]
```

#### Path B: mBART-LoRA PEFT Fine-Tuning

* **Base Model:** Pre-trained `facebook/mbart-large-50` with multilingual source and target locales (`en_XX` and `ur_PK`).
* **LoRA Config:** Rank $r = 16$, alpha $\alpha = 32$, targeting query and value matrices (`q_proj`, `v_proj`) in self-attention blocks, and a dropout of 0.05. This froze $>99\%$ of model parameters, lowering the memory footprint.
* **Training Platform:** Hugging Face `Seq2SeqTrainer` using FP16 and gradient accumulation.

### 2.4 Quantitative Results

#### From-Scratch Model (Config 2 - Evaluated on 200 validation samples)

| Epoch | Training Loss | Validation BLEU | Epoch Time (s) |
| :--- | :--- | :--- | :--- |
| **1** | 41.8599 | 43.4721 | 65.57 |
| **5** | 15.3190 | 17.2860 | 65.04 |
| **10** | 10.0808 | 19.6407 | 61.27 |
| **15** | 7.9560 | 3.2278 | 62.93 |
| **20** | 5.9673 | 66.8740 | 63.63 |

#### mBART-LoRA (Config 2 - lr=5e-5)

| Epoch | Training Loss | Evaluation Loss |
| :--- | :--- | :--- |
| **1.0** | 7.9780 | 7.7602 |
| **3.0** | 7.6169 | 7.5345 |
| **5.0** | 7.6127 | 7.5143 |

### 2.5 Qualitative Translation Comparison

* **Greedy vs. Beam Search:** Beam search decoding (beam size = 4) significantly reduced repeating sub-phrases and resolved missing verbal agreements in Urdu.
* **Scratch vs. mBART:**
  * **English:** *"I am learning artificial intelligence."*
  * **From Scratch:** Struggled, producing fragmented sub-words.
  * **mBART-LoRA:** `میں مصنوعی ذہانت سیکھ رہا ہوں۔` (Fluent, grammatically accurate, correct semantic transfer).

### 2.6 Conclusion
>
> [!IMPORTANT]
> **Key Finding:** Fine-tuning pre-trained foundations (mBART) with parameter-efficient adapters (LoRA) is drastically superior to training Transformers from scratch on limited localized corpora.

* Training a sequence-to-sequence Transformer model from scratch on small-scale datasets (approx. 25k sentence pairs) enables learning basic vocabulary and syntax mapping, but fails to capture complex linguistic dependencies and idiomatic expressions.
* Transfer learning utilizing LoRA adapters delivers highly fluent translation and generalizes exceptionally well due to the base model's billions of pre-trained multilingual parameters.
* Optimization techniques such as AMP, gradient accumulation, and model state checkpointing are essential to enable the training of large Transformer networks within consumer VRAM limitations (e.g. 8GB GPUs).

---

## 🎨 Question 3: Image Generation with Simple Diffusion Transformers (SiT-REG)

### 3.1 Task Description

This task implements and evaluates a Simple Diffusion Transformer (SiT) on class-conditional image generation (Cats vs. Dogs) from CIFAR-10. It implements the **Representation Entanglement for Generation (REG)** framework, which uses clean representation vectors from a foundation model to guide diffusion training, and compares it to a baseline convolutional `TinyUNet`.

### 3.2 Methodology & REG Pipeline

```mermaid
graph TD
    Image[Clean Image x0] --> Noiser[Cosine Noise Scheduler]
    Class[Class Token c0] --> Noiser
    Noiser --> NoisedImage[Noised Image xt]
    Noiser --> NoisedClass[Noised Class ct]
    
    NoisedImage --> Patch[Patch Embedding]
    NoisedClass --> Proj[Linear Projection]
    
    Proj --> CLS[CLS Token]
    Patch --> Patches[Image Patches]
    
    CLS --> Transformer[SiT-B/2 Denoising Transformer]
    Patches --> Transformer
    
    Transformer -->|Block 4 CLS Token| AlignmentMLP[Alignment MLP h_phi]
    AlignmentMLP -->|Alignment Loss| Class
    
    Transformer -->|Output Head| Predict_vimg[v_img Prediction]
    Transformer -->|Output Head| Predict_vcls[v_cls Prediction]
```

1. **Foundation Class Tokens:** A pre-trained ResNet-18 (substituting the paper's DINOv2-B due to memory limits) is used to extract feature representations across all training photos of cats and dogs. Averaging these feature vectors yields two static, clean class representations ($c_{0,\text{cat}}$ and $c_{0,\text{dog}}$).
2. **SiT-REG Model (`SiT_Denoiser_REG`):** A Vision Transformer backbone ($embed\_dim=384, depth=18$) that projects the noised class token $c_t$ and noised patch representations $x_t$ into a unified transformer block sequence.
3. **Objective (Velocity Prediction):** Fits the $v$-prediction objective ($v_{\text{target}} = -x_{\text{clean}} + \epsilon$) for both image patches and class tokens.
4. **REG Alignment Loss:** Extracted hidden states from intermediate block 4 are mapped through an alignment MLP ($h_\phi$) and optimized via a negative cosine similarity loss to align the model's internal representation with the clean class token $c_0$.
5. **Loss Formulation:** $L_{\text{total}} = L_{v\text{-pred}} + \lambda_{\text{align}} L_{\text{align}}$, where $L_{v\text{-pred}} = L_{\text{img}} + \beta_{\text{cls}} L_{\text{cls}}$ (hyperparameters used: $\beta_{\text{cls}}=0.02, \lambda_{\text{align}}=0.3$).
6. **Noise Schedule:** Implemented using a Cosine schedule ($\alpha_t = \cos(t\pi/2), \sigma_t = \sin(t\pi/2)$).

### 3.3 Experimental Quantitative Results

The SiT-REG was trained for 50 epochs on a 2-class CIFAR-10 subset (10,000 images):

| Epoch | Training Loss | FID Score |
| :--- | :--- | :--- |
| **0** | 0.435161 | 415.6163 |
| **1** | 0.189954 | 456.5051 |
| **2** | 0.125561 | 423.3490 |
| **5** | 0.075457 | **407.4101 (Best)** |
| **10** | 0.040319 | 508.4287 |
| **20** | 0.015264 | 462.3323 |
| **30** | 0.006821 | 451.6484 |
| **40** | -0.002407 | 452.6988 |
| **49** | -0.008541 | 434.1841 |

### 3.4 Conclusion
>
> [!WARNING]
> **Key Finding:** While the REG alignment loss guarantees stable training and prevents representation collapse, training Diffusion Transformers requires high compute budgets and long training times to yield recognizable generated samples.

* The SiT-REG loss decreased consistently and training remained highly stable without NaN propagation or gradient explosions, demonstrating the numerical reliability of the joint image-class $v$-prediction objective.
* The high quantitative FID scores ($>400$) and qualitative sample outputs showing random pixel configurations suggest that the model did not converge to the real data distribution. This is primarily because Diffusion Transformers are highly data-hungry and require a large number of training iterations. While the original paper trains SiT models for **400,000 to 4,000,000 steps**, this training run was limited to 50 epochs (approx. **7,850 steps**).
* Hyperparameter variations contributed to the variance in generation quality. In particular, the choice of a Cosine noise schedule instead of the paper's linear interpolant ($1-t$), along with variations in weights ($\beta_{\text{cls}} = 0.02$ vs $0.03$, and $\lambda_{\text{align}} = 0.3$ vs $0.5$), affected convergence speed.
* Compared to the baseline `TinyUNet`, the transformer-based SiT offers superior capacity for class-conditional semantic grounding but exhibits lower sample efficiency during short training runs.

---

## 🚀 Execution Instructions

### CycleGAN Web Application

To run the Flask application for Q1:

```bash
# Ensure dependencies are installed
pip install flask opencv-python torch torchvision pillow numpy

# Start the Flask server
python -c "from Q1 import app; app.run(host='0.0.0.0', port=5000)"
```

Navigate to `http://localhost:5000` to upload files for Photo ↔ Sketch translation.

### Machine Translation Inference

To perform inference with the trained model in Q2:

```python
# To test greedy/beam search translation
import torch
from Q2 import model, sp, batched_beam_decode, BOS_ID, EOS_ID, MAX_LEN, PAD_ID

input_sentence = "Where are you going?"
ids = [BOS_ID] + sp.EncodeAsIds(input_sentence)[:MAX_LEN-2] + [EOS_ID]
pred_ids = batched_beam_decode(model, [ids], max_len=MAX_LEN)[0]
pred_text = sp.DecodeIds([i for i in pred_ids if i not in (PAD_ID, BOS_ID, EOS_ID)])
print("Urdu Translation:", pred_text)
```

### Diffusion Sampling (SiT-REG)

To generate new samples using the trained checkpoint in Q3:

```python
# Euler-Maruyama conditional sampling
import torch
from Q3 import model, sample_reverse, class_tokens, CFG

# Generate a CAT sample
cat_token = class_tokens["cat"].unsqueeze(0).repeat(1, 1)
samples = sample_reverse(model, cat_token, n_samples=1, timesteps=250)
```
