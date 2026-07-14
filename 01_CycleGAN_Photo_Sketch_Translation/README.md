# Unpaired Image-to-Image Translation: Photo ↔ Sketch via CycleGAN & Interactive Web UI

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![TorchVision](https://img.shields.io/badge/TorchVision-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)

---

## Executive Summary

This repository implements **Cycle-Consistent Adversarial Networks (CycleGAN)** from scratch in **PyTorch** for bidirectional, unpaired image-to-image translation between **Real Photographs (Domain A)** and **Artistic Sketches (Domain B)**.

Unlike paired translation architectures (such as Pix2Pix) which require pixel-aligned input-output training pairs, CycleGAN learns mappings across independent visual domains by enforcing **Cycle-Consistency** ($G_{B \to A}(G_{A \to B}(x)) \approx x$) and **Identity Preservation** ($G_{A \to B}(y) \approx y$).

In addition to the deep learning architecture and training pipeline, this project features an interactive **Flask Web Application** equipped with an automated **Computer Vision Domain Classifier** (`OpenCV`) that dynamically inspects uploaded images, identifies whether an input is a photograph or a sketch, and routes it through the corresponding generator.

---

## System Architecture & Flow

```mermaid
graph LR
    subgraph DomainA [Domain A: Real Photographs]
        PA[Real Photo x]
    end
    
    subgraph DomainB [Domain B: Artistic Sketches]
        SB[Real Sketch y]
    end
    
    PA -->|Generator G_A2B| FB[Synthetic Sketch G_A2B x]
    FB -->|Generator G_B2A| RA[Recovered Photo G_B2A FB]
    
    SB -->|Generator G_B2A| FA[Synthetic Photo G_B2A y]
    FA -->|Generator G_A2B| RB[Recovered Sketch G_A2B FA]
    
    PA -->|Discriminator D_A| DA[PatchGAN D_A Real/Fake]
    FA -->|Discriminator D_A| DA
    
    SB -->|Discriminator D_B| DB[PatchGAN D_B Real/Fake]
    FB -->|Discriminator D_B| DB
```

### 1. ResNet-9 Generators ($G_{A \to B}, G_{B \to A}$)

The generators follow a 9-block Residual Network architecture designed to preserve structural details at high resolutions:

* **Initial Convolution**: Reflection Padding (`ReflectionPad2d`) + $7 \times 7$ Conv + Instance Normalization (`InstanceNorm2d`) + ReLU.
* **Downsampling**: Two strided $3 \times 3$ convolutions ($stride=2$) doubling spatial channels from $64 \to 128 \to 256$.
* **Residual Bottleneck**: 9 consecutive `ResnetBlock` modules utilizing Reflection Padding and Instance Normalization to prevent checkerboard artifacts and preserve spatial semantics across transformations.
* **Upsampling**: Two fractionally-strided transposed convolutions (`ConvTranspose2d`, $stride=2$) halving feature channels back to $256 \to 128 \to 64$.
* **Output Layer**: $7 \times 7$ Convolution + `Tanh` activation mapping output tensors to the canonical $[-1, 1]$ RGB range.

### 2. $70 \times 70$ PatchGAN Discriminators ($D_A, D_B$)

Unlike standard whole-image classifiers, the discriminators use a **PatchGAN (`NLayerDiscriminator`)** architecture:

* Evaluates whether local $70 \times 70$ overlapping image patches are real or synthesized.
* Penalizes high-frequency structural artifacts and encourages realistic edge textures.

---

## Mathematical Objective Functions

The full objective combines three complementary losses:

### 1. Least Squares Adversarial Loss (LSGAN)

Prevents vanishing gradients during early generator training using Mean Squared Error ($\mathcal{L}_{\text{MSE}}$):
$$\mathcal{L}_{\text{GAN}}(G, D, X, Y) = \mathbb{E}_{y \sim p_{\text{data}}(y)} \left[(D(y) - 1)^2\right] + \mathbb{E}_{x \sim p_{\text{data}}(x)} \left[(D(G(x)))^2\right]$$

### 2. Cycle-Consistency L1 Loss

Enforces invertibility so that translating an image to the target domain and back reconstructs the original input:
$$\mathcal{L}_{\text{cycle}}(G, F) = \mathbb{E}_{x \sim p_{\text{data}}(x)} \left[\|F(G(x)) - x\|_1\right] + \mathbb{E}_{y \sim p_{\text{data}}(y)} \left[\|G(F(y)) - y\|_1\right]$$

### 3. Identity Preservation L1 Loss

Ensures color tint and structural stability when target domain images are fed into the generator:
$$\mathcal{L}_{\text{identity}}(G, F) = \mathbb{E}_{y \sim p_{\text{data}}(y)} \left[\|G(y) - y\|_1\right] + \mathbb{E}_{x \sim p_{\text{data}}(x)} \left[\|F(x) - x\|_1\right]$$

### Full Objective

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{GAN}}(G_{A \to B}, D_B) + \mathcal{L}_{\text{GAN}}(G_{B \to A}, D_A) + \lambda_{\text{cycle}} \mathcal{L}_{\text{cycle}}(G_{A \to B}, G_{B \to A}) + \lambda_{\text{identity}} \mathcal{L}_{\text{identity}}(G_{A \to B}, G_{B \to A})$$

---

## Hyperparameters & Training Configuration

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Input Resolution** | $128 \times 128 \times 3$ | RGB image dimensions |
| **Batch Size** | $16$ | Mini-batch size across paired/unpaired data |
| **Learning Rate** | $2 \times 10^{-4}$ | Adam Optimizer initial learning rate |
| **Adam Betas** | $(0.5, 0.999)$ | Momentum coefficients ($\beta_1=0.5$ stabilizes GAN training) |
| **$\lambda_{\text{cycle}}$** | $10.0$ | Cycle-consistency loss weighting factor |
| **$\lambda_{\text{identity}}$** | $5.0$ | Identity preservation weighting factor ($0.5 \times \lambda_{\text{cycle}}$) |
| **Replay Buffer Size** | $50$ | Experience replay buffer holding generated samples to stabilize $D$ |
| **Precision** | `AMP (FP16)` | PyTorch Automatic Mixed Precision via `GradScaler` |

---

## Computer Vision Domain Detection & Flask Interactive UI

The interactive web application (`launch_flask_ui()`) allows users to upload any image and converts it automatically without requiring manual domain selection.

```mermaid
flowchart TD
    User([User Uploads Image]) --> CV[Heuristic Domain Classifier OpenCV]
    CV --> Canny[Canny Edge Density Thresholding]
    CV --> HSV[HSV Saturation & Grayscale Variance Analysis]
    
    Canny & HSV --> Decision{Detected Domain?}
    Decision -->|High Saturation / Grayscale Shading| Photo[Domain A: Photo]
    Decision -->|High Edge Density / Low Saturation| Sketch[Domain B: Sketch]
    
    Photo -->|Route to G_A2B| GenSketch[Generated Artistic Sketch]
    Sketch -->|Route to G_B2A| GenPhoto[Generated Photorealistic Image]
    
    GenSketch & GenPhoto --> UI([Render Side-by-Side Comparison & Download])
```

### Domain Detection Algorithm (`detect_sketch_or_photo`)

1. **Edge Density**: Computes Canny edges (`cv2.Canny`). Sketches display sparse, sharp contour densities compared to dense photographic texture.
2. **Color Saturation**: Converts RGB to HSV (`cv2.COLOR_RGB2HSV`). Real photos exhibit higher mean saturation channels.
3. **Brightness Variance**: Evaluates standard deviation of grayscale intensities (`cv2.cvtColor`).

---

## Directory Structure

```text
01_CycleGAN_Photo_Sketch_Translation/
├── CycleGAN_Photo_Sketch_Translation.ipynb  # Interactive Jupyter Notebook (Full Implementation & UI)
├── README.md                                # Comprehensive Project Documentation
├── almightyj_dataset/                       # Dataset directory (Photos & Sketches)
│   ├── trainA/                              # Training Domain A (Real Photos)
│   └── trainB/                              # Training Domain B (Sketches)
└── outputs/                                 # Training sample visualizations & model checkpoints
```

---

## How to Run

1. Open `CycleGAN_Photo_Sketch_Translation.ipynb` in Jupyter Notebook or VS Code.
2. Execute all cells sequentially. The notebook self-configures CUDA/CPU fallbacks and loads or trains the CycleGAN models.
3. The final cell launches an embedded **Flask Web Application** accessible locally at `http://127.0.0.1:5000`.
