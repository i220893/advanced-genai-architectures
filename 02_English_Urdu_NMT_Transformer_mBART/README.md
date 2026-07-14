# Neural Machine Translation (English ↔ Urdu): Custom Transformer & Fine-Tuned mBART-50

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT--LoRA-Efficient-20B2AA?style=for-the-badge)
![SacreBLEU](https://img.shields.io/badge/Metric-SacreBLEU-4B8BBE?style=for-the-badge)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)

---

## Executive Summary

This repository explores and compares two distinct paradigms for **English-to-Urdu Neural Machine Translation (NMT)**—a structurally complex low-resource language pair spanning different script families (Latin vs. Perso-Arabic Nastaliq):

1. **Part 1: Custom Sequence-to-Sequence Transformer Built from Scratch**: Implements a full PyTorch encoder-decoder Transformer with custom Byte-Pair Encoding (`SentencePiece`), Sinusoidal Positional Embeddings, Multi-Head Self-Attention, Label Smoothing Regularization, Noam Warmup Learning Rate Schedule, and Auto-Regressive Beam Search Decoding.
2. **Part 2: Parameter-Efficient Fine-Tuning (PEFT / LoRA) of Multilingual BART (`mBART-50`)**: Leverages pre-trained multilingual sequence-to-sequence representations (`facebook/mbart-large-50-many-to-many-mmt`) and injects trainable Low-Rank Adaptation (**LoRA**) adapter matrices into attention projection layers while freezing base model weights.

---

## Architectural Comparison & Flow Diagram

```mermaid
graph TD
    Input([English Source Sentence]) --> TokenizerSplit{Translation Pipeline}
    
    subgraph Scratch [Part 1: Custom Seq2Seq Transformer from Scratch]
        TokenizerSplit -->|SentencePiece BPE Vocab 16k| Emb1[Token + Sinusoidal Positional Embedding]
        Emb1 --> Enc1[6-Layer PyTorch Transformer Encoder]
        Enc1 --> Dec1[6-Layer Transformer Decoder + Cross-Attention]
        Dec1 --> Beam1[Beam Search Decoder k=4]
    end
    
    subgraph Pretrained [Part 2: Pre-Trained mBART-50 + PEFT / LoRA]
        TokenizerSplit -->|MBart50TokenizerFast en_XX -> ur_PK| Emb2[mBART-50 Shared Embeddings]
        Emb2 --> LoRA[Frozen mBART-50 + Trainable LoRA Adapters W = W0 + AB]
        LoRA --> Beam2[Beam Search Generation]
    end
    
    Beam1 --> Out1([Urdu Translation Output])
    Beam2 --> Out2([Urdu Translation Output])
```

---

## Mathematical Formulations

### 1. Scaled Dot-Product & Multi-Head Attention

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$

$$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O, \quad \text{where } \text{head}_i = \text{Attention}(Q W_i^Q, K W_i^K, V W_i^V)$$

### 2. Noam Warmup Learning Rate Schedule

Stabilizes early Transformer training by scaling learning rate linearly for `warmup_steps` ($4000$) before decaying inversely with step square root:
$$\eta(\text{step}) = \text{factor} \cdot d_{\text{model}}^{-0.5} \cdot \min\left(\text{step}^{-0.5}, \; \text{step} \cdot \text{warmup}^{-1.5}\right)$$

### 3. Label Smoothing Regularization ($\epsilon = 0.1$)

Prevents overconfidence on noisy parallel training data by distributing probability mass uniformly across the vocabulary $V$:
$$y_k^{\text{smooth}} = (1 - \epsilon) y_k + \frac{\epsilon}{|V|}$$

### 4. Low-Rank Adaptation (LoRA)

Fine-tunes weight matrix $W_0 \in \mathbb{R}^{d \times k}$ via rank-$r$ decomposition ($r \ll \min(d, k)$):
$$W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} A B, \quad A \in \mathbb{R}^{d \times r}, \; B \in \mathbb{R}^{r \times k}$$

---

## Model & Training Configuration

| Parameter / Feature | Part 1: Custom Transformer | Part 2: Fine-Tuned mBART-50 (LoRA) |
| :--- | :--- | :--- |
| **Model Backbone** | Custom PyTorch Seq2Seq Transformer | `facebook/mbart-large-50-many-to-many-mmt` |
| **Tokenizer** | SentencePiece BPE (`vocab_size=16,000`) | `MBart50TokenizerFast` (`en_XX` $\to$ `ur_PK`) |
| **Hidden Dimension ($d_{\text{model}}$)** | $512$ | $1024$ |
| **Attention Heads / Layers** | $8$ heads, $6$ Encoder / $6$ Decoder layers | $16$ heads, $12$ Encoder / $12$ Decoder layers |
| **Feedforward Dim ($d_{\text{ff}}$)** | $4096$ | $4096$ |
| **Trainable Parameters** | ~45M (100% trainable) | ~600M base (Frozen) + ~3.5M LoRA Adapters |
| **Optimizer & Schedule** | Adam + Noam Schedule (`warmup=4000`) | AdamW + Linear Warmup Scheduler |
| **Decoding Strategy** | Batched Beam Search ($k=4$) | Auto-Regressive Beam Search |

---

## Datasets & Preprocessing Protocol

* **Primary Parallel Corpus**: English-Urdu Parallel Language Corpus (`parallel-corpus-for-english-urdu-language`).
* **Secondary Multilingual Corpus**: UMC005 English-Urdu Bible & Quran parallel dataset (`umc005-corpus`).
* **Preprocessing**: Sequences formatted with `[BOS]` and `[EOS]` tokens. Dynamic sequence padding via custom `collate_fn`.

---

## Evaluation Protocol & Quantitative BLEU Metrics

Evaluation is performed using **SacreBLEU** and HuggingFace `evaluate`:

* **Corpus BLEU Score**: Measures n-gram precision penalized for brevity against human reference translations.
* **Qualitative Testing**: Evaluates fluency and grammatical agreement across test sentences.

---

## Directory Structure

```text
02_English_Urdu_NMT_Transformer_mBART/
├── English_Urdu_NMT_Transformer_mBART.ipynb # Complete Notebook (Scratch Transformer + LoRA Fine-Tuning)
├── README.md                                # Comprehensive Project Documentation
├── datasets/                                # Parallel English-Urdu corpus directories
├── outputs/                                 # Custom Transformer checkpoints & SentencePiece model
└── outputs_mbart/                           # Fine-tuned LoRA adapter checkpoints & evaluation metrics
```

---

## How to Run

1. Open `English_Urdu_NMT_Transformer_mBART.ipynb` in Jupyter Notebook or VS Code.
2. Run Part 1 cells to train/load the custom PyTorch Seq2Seq Transformer and evaluate its BLEU score.
3. Run Part 2 cells to fine-tune or evaluate the pre-trained mBART-50 model with LoRA adapters.

---

## Conclusion & Key Findings

> [!IMPORTANT]
> **Key Finding:** Fine-tuning pre-trained foundations (`mBART-Large-50`) with parameter-efficient adapters (`LoRA`) drastically outperforms training custom sequence-to-sequence Transformers from scratch on limited localized corpora.

* **Limitations of From-Scratch Training on Low-Resource Corpora**: Training a 6-layer sequence-to-sequence Transformer from scratch on ~24.5k sentence pairs enables learning foundational vocabulary and basic syntactic alignment. However, data sparsity restricts the model from reliably resolving morphosyntactic agreements and complex Perso-Arabic Nastaliq sentence constructions.
* **Superiority of Parameter-Efficient Fine-Tuning (LoRA)**: Injecting rank-16 Low-Rank Adaptation (`LoRA`) matrices into self-attention query/value projections ($q_{\text{proj}}, v_{\text{proj}}$) while freezing $>99\%$ of base model parameters achieves state-of-the-art fluency and grammatical agreement (`میں مصنوعی ذہانت سیکھ رہا ہوں۔`) by leveraging billions of multilingual pre-trained parameters.
* **Decoding Strategy Impact**: Auto-regressive Beam Search decoding ($k=4$) significantly reduces degenerate repetition and resolves grammatical omissions compared to greedy decoding.
