# Deep Learning Lab – Self-Learning Programs (Continuous Evaluation)

**Student Name:** Sudheeptha  
**USN:** 1BF24AI165  
**Repository:** Deep-Learning-Lab-1BF24AI165  

---

## Repository Overview
This repository contains my comprehensive Deep Learning Self-Learning Lab Programs (`Program_01.ipynb`, `DEL_2.ipynb`, `DEL_3.ipynb`, `DEL_4.ipynb`, `DEL_5.ipynb`, and `DEL_6.ipynb`) developed as part of the Continuous Evaluation coursework. Implemented in Python using PyTorch, Torchvision, NumPy, Librosa, SciPy, Scikit-learn, and the Hugging Face ecosystem, these notebooks progress from foundational neural network optimization and regularization on grayscale clothing images to spatial convolution mechanics from scratch, Convolutional Neural Networks (CNNs), residual skip connections, transfer learning with pretrained lightweight architectures, visual model explainability via Grad-CAM, multi-kernel 1D CNN architectures with gated convolutions for NLP text classification, Recurrent Neural Networks (RNNs) with Backpropagation Through Time (BPTT) built from scratch in NumPy, and comparative gated sequence modeling (`SimpleRNN`, `LSTM`, `GRU`) with gradient clipping and padding-masked stacked bidirectional architectures.

---

## Technologies & Libraries Used
- **Programming Language:** Python 3
- **Deep Learning Frameworks:** PyTorch (`torch`), Torchvision (`torchvision`)
- **Scientific Computing & Audio Processing:** NumPy (`numpy`), SciPy (`scipy`), Librosa (`librosa`), Scikit-learn (`scikit-learn`)
- **Open-Source AI Ecosystem:** Hugging Face (`datasets`, `huggingface_hub`)
- **Data Manipulation & Visualization:** Pandas (`pandas`), Matplotlib (`matplotlib`)
- **Development Environment:** Jupyter Notebook / JupyterLab

---

## Repository Structure
- `Program_01.ipynb` — Lab Program 1: Gradient Descent, Optimizers, Regularization & Residual MLP
- `DEL_2.ipynb` — Lab Program 2: Hugging Face Hub, NumPy Conv/Pool & CIFAR-10 CNN
- `DEL_3.ipynb` — Lab Program 3: Residual CNN, Data Augmentation, Transfer Learning (`MobileNetV3-Small`), Feature Maps & Grad-CAM
- `DEL_4.ipynb` — Lab Program 4: Multi-Kernel 1D CNN vs. Mean-Pooled Baseline & Gated Convolution (GLU) Ablation on AG News
- `DEL_5.ipynb` — Lab Program 5: NumPy Vanilla RNN, Backpropagation Through Time (BPTT), Numerical Gradient Verification, Hidden-State Evolution & Spoken Digit MFCC Classification
- `DEL_6.ipynb` — Lab Program 6: `SimpleRNN` vs. `LSTM` vs. `GRU` Synthetic Memory Task, Vanishing/Exploding Gradients, Gradient Clipping & Masked Stacked Bidirectional Sentiment Classifier
- `README.md` — Comprehensive documentation for all continuous evaluation programs
- `.gitignore` — Excludes bulky datasets (`data/`) and Jupyter checkpoints

---

# Deep Learning Lab – Program 1 (`Program_01.ipynb`)

## 1. Overview
This program investigates the core mechanics of training deep neural networks using Python and PyTorch on a subset of the **Fashion-MNIST** dataset. It systematically evaluates how gradient estimation strategies, adaptive optimization algorithms, learning-rate schedules, regularization techniques, and architectural skip connections affect convergence speed, generalization, and overfitting.

## 2. Dataset Details
- **Dataset:** Fashion-MNIST
- **Description:** A benchmark image classification dataset consisting of 28x28 grayscale images of clothing and footwear items across **10 distinct classes**:
  - `0`: T-shirt/top | `1`: Trouser | `2`: Pullover | `3`: Dress | `4`: Coat
  - `5`: Sandal | `6`: Shirt | `7`: Sneaker | `8`: Bag | `9`: Ankle boot
- **Hardware Target:** Designed and optimized to execute efficiently on CPU.

## 3. Detailed Experiments Covered
1. **Batch Gradient Descent (BGD):** Computes gradients over the entire training dataset before performing a single parameter update, providing stable updates at high computational cost per step.
2. **Stochastic Gradient Descent (SGD):** Updates weights after every single training sample, introducing high variance in updates that helps escape shallow local minima.
3. **Mini-Batch Gradient Descent:** Balances computational vectorization and gradient stability by updating parameters on small fixed-size subsets (mini-batches) of the data.
4. **Multilayer Perceptron (MLP):** Constructs a fully connected feedforward neural network with non-linear activation functions to learn hierarchical feature representations from flattened pixel vectors.
5. **Comparison of Optimization Algorithms:**
   - **Vanilla SGD:** Standard first-order gradient updates with a fixed learning rate.
   - **SGD with Momentum:** Accelerates convergence along consistent gradient directions and dampens oscillations using an exponentially decaying moving average of past gradients.
   - **RMSprop:** Adapts the learning rate per parameter by dividing gradients by a running average of their recent magnitudes.
   - **Adam (Adaptive Moment Estimation):** Combines first-moment (momentum) and second-moment (RMSprop) adaptive estimates with bias correction for rapid convergence.
6. **Learning-Rate Scheduling:** Dynamically decays the learning rate across training epochs to allow large exploratory steps early in training and fine-grained convergence near minima.
7. **Overfitting Investigation:** Analyzes the divergence between training loss/accuracy and validation loss/accuracy when model capacity exceeds dataset complexity.
8. **Dropout Regularization:** Randomly deactivates a fraction of neurons during each forward pass to prevent feature co-adaptation and improve generalization.
9. **L2 Regularization (Weight Decay):** Adds a squared magnitude penalty to the loss function to constrain weight growth and smooth decision boundaries.
10. **Data Augmentation:** Applies random geometric and spatial transformations to training samples on the fly to artificially expand dataset diversity and reduce variance.
11. **Early Stopping:** Monitors validation loss during training and halts optimization once validation performance stops improving, preserving the best generalizing checkpoint.
12. **Plain MLP vs. Residual MLP Comparison:** Evaluates how adding identity skip connections (`y = F(x) + x`) improves gradient flow and mitigates degradation in deeper feedforward architectures.

## 4. Execution Instructions
1. Clone or download this repository.
2. Ensure `torch`, `torchvision`, `numpy`, `pandas`, and `matplotlib` are installed.
3. Open `Program_01.ipynb` in Jupyter Notebook or JupyterLab.
4. Execute all cells sequentially from top to bottom.

## 5. Learning Objectives
- Understand trade-offs across Batch, Stochastic, and Mini-Batch Gradient Descent.
- Empirically compare convergence behavior across SGD, Momentum, RMSprop, and Adam.
- Apply learning-rate scheduling to stabilize late-stage optimization.
- Diagnose overfitting and mitigate it using Dropout, L2 weight decay, data augmentation, and early stopping.
- Understand the role of residual skip connections in stabilizing deep neural network training.

---

# Deep Learning Lab – Program 2 (`DEL_2.ipynb`)

## 1. Overview
This program bridges modern open-source AI tooling with low-level computer vision fundamentals. First, it introduces the **Hugging Face Hub**, programmatic dataset streaming/loading, and standardized **Model Cards**. Second, it builds **2D Convolution** and **2D Max-Pooling** operations completely from scratch using **NumPy** to examine how kernel size, stride, and padding govern spatial dimensions. Finally, it implements, trains, and evaluates a multi-layer **Convolutional Neural Network (CNN)** in **PyTorch** on the **CIFAR-10** dataset.

## 2. Dataset Details
- **Dataset:** CIFAR-10
- **Description:** A widely used computer vision benchmark consisting of **60,000 RGB color images** of resolution 32x32x3 across **10 object categories**:
  - `plane`, `car`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`
- **Data Split:** 50,000 training images and 10,000 test images.
- **Hardware Target:** Automatically detects and utilizes NVIDIA CUDA GPU (`cuda`) when available, falling back seamlessly to CPU.

## 3. Detailed Experiments & Modules Covered
1. **Hugging Face Hub, Dataset Loading & Model Cards:**
   - **Hugging Face Hub Architecture:** Explores how pre-trained models, datasets, and evaluation artifacts are hosted, versioned, and shared across the ML community.
   - **Programmatic Dataset Loading (`datasets`):** Uses `load_dataset("uoft-cs/cifar10")` to fetch Apache Arrow-backed datasets, inspect split structures (`train`, `test`), and extract class label mappings.
   - **Model Card Inspection (`huggingface_hub`):** Uses `ModelCard.load("google/vit-base-patch16-224")` to parse structured YAML metadata (tags, license, training datasets) alongside documentation covering architecture design, intended uses, biases, and limitations.
2. **2D Convolution from Scratch using NumPy (`conv2d_numpy`):**
   - Implements zero-padding around 2D spatial matrices using `np.pad`.
   - Performs sliding-window element-wise multiplication and summation across input patches using a 3x3 vertical edge-detection kernel.
3. **2D Max-Pooling from Scratch using NumPy (`maxpool2d_numpy`):**
   - Implements spatial downsampling by extracting maximum activation values over non-overlapping 2x2 windows (`pool_size=2, stride=2`), reducing spatial dimensionality while preserving dominant features.
4. **Exploration of Kernel Size, Stride & Padding:**
   - Verifies spatial output dimension behavior governed by `H_out = floor((H + 2P - K) / S) + 1`:
   - **Experiment 1 – Valid Padding (`K=3, S=1, P=0`):** Reduces a 5x5 input to a 3x3 output feature map.
   - **Experiment 2 – Same Padding (`K=3, S=1, P=1`):** Preserves the exact 5x5 spatial resolution of the input.
   - **Experiment 3 – Strided Convolution (`K=3, S=2, P=1`):** Downsamples the 5x5 input directly to 3x3 via stride-2 stepping.
   - **Experiment 4 – Max Pooling (`2x2, S=2`):** Compresses a 5x5 activation map down to 2x2.
5. **Basic CNN for CIFAR-10 Classification (PyTorch):**
   - **Preprocessing Pipeline:** Converts PIL images to PyTorch tensors (`transforms.ToTensor()`) and normalizes RGB channels (`mean=(0.5, 0.5, 0.5)`, `std=(0.5, 0.5, 0.5)`).
   - **Network Architecture (`BasicCNN`):**
     - **Conv Block 1:** `Conv2d(3 -> 32, kernel_size=3, padding=1)` -> `ReLU` -> `MaxPool2d(2, 2)` (Output: 32x16x16)
     - **Conv Block 2:** `Conv2d(32 -> 64, kernel_size=3, padding=1)` -> `ReLU` -> `MaxPool2d(2, 2)` (Output: 64x8x8)
     - **Classifier Head:** `Flatten()` -> `Linear(4096 -> 256)` -> `ReLU` -> `Dropout(0.3)` -> `Linear(256 -> 10)`
   - **Training & Results:** Trained for 5 epochs with Cross-Entropy Loss and Adam (`lr=0.001`), steadily reducing loss from `1.3567` to `0.6497` and achieving **`72.40%` test accuracy** across all 10,000 test images, visualized via a training loss curve.

## 4. Execution Instructions
1. Clone or download this repository.
2. Install required dependencies: `pip install torch torchvision numpy matplotlib datasets huggingface_hub`.
3. Open `DEL_2.ipynb` in Jupyter Notebook or JupyterLab.
4. Run all cells sequentially to execute the Hugging Face demonstrations, NumPy spatial tests, and CIFAR-10 CNN training/evaluation.

## 5. Learning Objectives
- Utilize the Hugging Face Hub to load datasets programmatically and evaluate standardized Model Cards for reproducibility and governance.
- Master the mathematical and algorithmic foundations of 2D convolution and max-pooling by implementing them from first principles in NumPy.
- Predict and verify how kernel size, stride, and padding alter feature map dimensions.
- Architect, train, regularize, and evaluate an end-to-end Convolutional Neural Network in PyTorch for multi-class RGB image classification.

---

# Deep Learning Lab – Program 3 (`DEL_3.ipynb`)

## 1. Overview
This program explores modern convolutional architecture design, transfer learning strategies, and visual model interpretability in **PyTorch**. First, it implements **Residual Connections** (`y = F(x) + x`) with **Batch Normalization** and **Data Augmentation** to compare a **Plain CNN** against an identically deep **Residual CNN** on **CIFAR-10**. Second, it leverages a pretrained lightweight convolutional network (**`MobileNetV3-Small`**) to compare **Frozen Feature Extraction** against **Partial Fine-Tuning** on a CIFAR-10 subset. Finally, it visualizes intermediate **CNN Feature Maps** and generates **Grad-CAM (Gradient-weighted Class Activation Mapping)** heatmaps to explain model predictions.

## 2. Dataset Details
- **Dataset:** CIFAR-10 (Full dataset for Plain vs. Residual CNN; 5,000-image training subset & 1,000-image test subset resized to `128x128` for MobileNetV3-Small transfer learning)
- **Classes:** `plane`, `car`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`
- **Hardware Target:** Automatically detects and utilizes NVIDIA CUDA GPU (`cuda`) when available, falling back seamlessly to CPU.

## 3. Detailed Experiments & Modules Covered
1. **Data Augmentation & Batch Normalization Pipeline:**
   - Applies random spatial cropping (`RandomCrop(32, padding=4)`), horizontal flipping (`RandomHorizontalFlip`), and photometric jittering (`ColorJitter`) alongside channel-wise CIFAR-10 normalization (`mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2470, 0.2435, 0.2616)`).
   - Incorporates `nn.BatchNorm2d` after convolutional layers (`bias=False`) to stabilize internal covariate shift and accelerate convergence.
2. **Plain CNN vs. Residual CNN (`PlainBlock` vs. `ResidualBlock`):**
   - Constructs two matched convolutional architectures (`32 -> 64 -> 128` channels, Adaptive Average Pooling, Linear head) differing solely in residual skip connections with `1x1` projection shortcuts for downsampling stages.
   - Trains both networks using `AdamW` and `CosineAnnealingLR`, plotting comparative training loss and test accuracy curves across epochs.
3. **Transfer Learning with Pretrained Lightweight CNN (`MobileNetV3-Small`):**
   - Loads ImageNet-1K pretrained `mobilenet_v3_small` (`MobileNet_V3_Small_Weights.DEFAULT`) and adapts the final classifier layer (`Linear(in_features -> 10)`) for CIFAR-10.
   - **Frozen Feature Extraction:** Freezes all convolutional feature blocks (`model.features`) and trains only the classification head.
   - **Partial Fine-Tuning:** Freezes early low-level feature extractors (blocks `0–8`) while unfreezing high-level inverted residual blocks (`9–12`) and the classifier head with a lower learning rate (`3e-4`), comparing trainable parameter counts and subset test accuracy.
4. **Feature Map & Grad-CAM Explainability Visualizations:**
   - **Intermediate Feature Map Visualization:** Extracts and plots the first 16 spatial activation channels from the Residual CNN stem layer to inspect low-level edge and texture detectors.
   - **Grad-CAM Implementation (`GradCAM`):** Registers PyTorch forward and full backward hooks on the final convolutional block (`features[-1]`) of the partially fine-tuned `MobileNetV3-Small`, computes global-average-pooled gradient weights, applies ReLU and bilinear upsampling, and overlays class-discriminative localization heatmaps onto test images.

## 4. Execution Instructions
1. Clone or download this repository.
2. Ensure `torch`, `torchvision`, `numpy`, and `matplotlib` are installed.
3. Open `DEL_3.ipynb` in Jupyter Notebook or JupyterLab.
4. Execute all cells sequentially to train and compare the Plain/Residual CNNs, run MobileNetV3-Small transfer learning experiments, and render feature maps and Grad-CAM heatmaps.

## 5. Learning Objectives
- Implement residual skip connections with projection shortcuts and understand their impact on gradient propagation compared to plain convolutional networks.
- Apply data augmentation and batch normalization to improve generalization and training stability.
- Contrast frozen feature extraction with partial layer unfreezing in pretrained lightweight vision backbones (`MobileNetV3-Small`).
- Interpret convolutional network representations using intermediate feature maps and Grad-CAM visual explanations.

---

# Deep Learning Lab – Program 4 (`DEL_4.ipynb`)

## 1. Overview
This program explores 1D Convolutional Neural Networks for Natural Language Processing (NLP) text classification in **PyTorch**. First, it builds a **Mean-Pooled Embedding Baseline** to establish a bag-of-words benchmark on the **AG News** topic classification dataset. Second, it implements a **Multi-Kernel 1D CNN** (Kim-style parallel `Conv1d` branches with kernel sizes `3`, `4`, and `5`) to capture local multi-scale n-gram phrases. Finally, it introduces a student-designed architectural extension—**Gated Convolution via Gated Linear Units (GLU)**—and conducts an **ablation study** evaluating parameter count, training time, test accuracy, and macro F1-score across all three models.

## 2. Dataset Details
- **Dataset:** AG News (`fancyzhx/ag_news` via Hugging Face `datasets`)
- **Description:** A news topic classification benchmark containing **127,600 news articles** across **4 balanced categories**:
  - `0`: World | `1`: Sports | `2`: Business | `3`: Sci/Tech
- **Data Split:** 108,000 training articles, 12,000 validation articles (90/10 stratified/seeded split), and 7,600 test articles.
- **Vocabulary & Sequence Processing:** Regex lowercase alphanumeric tokenization, top `25,000` vocabulary tokens (`<PAD>=0`, `<UNK>=1`), padded/truncated to `MAX_LEN = 128`.
- **Hardware Target:** Automatically detects and utilizes NVIDIA CUDA GPU (`cuda`) when available, falling back seamlessly to CPU.

## 3. Detailed Experiments & Modules Covered
1. **Mean-Pooled Embedding Baseline (`MeanPoolBaseline`):**
   - Projects token IDs into `128`-dimensional dense embeddings (`padding_idx=0`), computes length-normalized masked mean pooling across sequence positions, and classifies via `Dropout(0.3)` + `Linear(128 -> 4)`.
   - Serves as an order-invariant baseline to quantify the performance gain of local n-gram convolution filters.
2. **Multi-Kernel 1D CNN (`MultiKernelCNN`):**
   - Applies three parallel 1D convolutional branches (`kernel_sizes = (3, 4, 5)`, `100` filters each) over transposed token embeddings `(B, D, L)` followed by `ReLU` activation and global max-over-time pooling.
   - Concatenates pooled multi-scale n-gram representations (`300`-dim vector) into a regularized linear classifier (`Dropout(0.4)` + `Linear(300 -> 4)`).
3. **Student-Designed Extension — Multi-Kernel Gated 1D CNN (`GatedMultiKernelCNN`):**
   - Replaces standard `Conv1d + ReLU` blocks with **Gated Linear Units (GLU)**: each `Conv1d` branch outputs `2 * num_filters` channels split evenly into content activations $A$ and gating logits $B$, computing $A \odot \sigma(B)$ before global max-pooling.
   - Enables content-dependent soft gating over extracted n-gram features while retaining linear gradient pathways through the un-gated branch $A$.
4. **Ablation Study & Diagnostic Evaluation:**
   - Trains all three architectures for `5` epochs under identical random seeds (`SEED=42`), batch size (`128`), and Adam optimizer (`lr=1e-3`).
   - Evaluates and compares trainable parameters, wall-clock training time, Test Accuracy, Macro F1-Score, per-class `classification_report`, validation accuracy/loss curves, and qualitative inference predictions on unseen headlines.

## 4. Execution Instructions
1. Clone or download this repository.
2. Install required dependencies: `pip install torch numpy matplotlib datasets scikit-learn`.
3. Open `DEL_4.ipynb` in Jupyter Notebook or JupyterLab.
4. Execute all cells sequentially to preprocess AG News, train all three models, view the ablation table and validation curves, and run sample headline predictions.

## 5. Learning Objectives
- Formulate end-to-end NLP text preprocessing, vocabulary indexing, padding masking, and PyTorch `DataLoader` pipelines.
- Contrast order-invariant mean-pooled word embeddings against multi-kernel 1D convolutions capable of detecting 3-, 4-, and 5-gram phrase patterns.
- Design and implement Gated Linear Unit (GLU) 1D convolutions and rigorously isolate their contribution through controlled ablation experiments.

---

# Deep Learning Lab – Program 5 (`DEL_5.ipynb`)

## 1. Overview
This program implements a **Many-to-One Vanilla Recurrent Neural Network (RNN)** and **Backpropagation Through Time (BPTT)** completely from scratch using **NumPy**—without automatic differentiation frameworks. It verifies exact analytical gradient computation against central finite-difference numerical gradients, trains the sequential model on **Mel-Frequency Cepstral Coefficient (MFCC)** acoustic feature sequences to classify spoken digits (`0–9`), evaluates performance with a confusion matrix and classification report, and visualizes internal hidden-state dynamics across speech frames.

## 2. Dataset Details
- **Dataset:** Free Spoken Digit Dataset (FSDD)
- **Description:** An open audio dataset of **3,000 WAV recordings** (`8 kHz` sampling rate) of spoken digits across **10 classes (`0` through `9`)** recorded by multiple speakers.
- **Acoustic Feature Extraction (MFCC):** Extracts `13` MFCC coefficients per frame (`n_fft=256`, `hop_length=128`), pads/truncates sequences to `MAX_STEPS = 30` time steps (`shape: (30, 13)`), and applies training-split feature-wise z-score standardization.
- **Data Split:** Stratified 80/20 split (`2,400` training sequences, `600` test sequences).

## 3. Detailed Experiments & Modules Covered
1. **Pure NumPy Vanilla RNN (`NumPyRNN`):**
   - Initializes weight matrices (`W_xh`, `W_hh`, `W_hy`) using Xavier/Glorot scaling and bias vectors (`b_h`, `b_y`) with zeros.
   - Implements sequential forward propagation across time steps $t = 1 \dots T$ via $h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + b_h)$ followed by numerically stable softmax classification $\hat{y} = \text{softmax}(W_{hy} h_T + b_y)$ and cross-entropy loss.
2. **Backpropagation Through Time (BPTT) & Gradient Clipping:**
   - Unrolls the computational graph backwards from $t = T - 1$ down to $0$, accumulating parameter gradients (`dW_xh`, `dW_hh`, `db_h`, `dW_hy`, `db_y`) through the $\tanh$ derivative $1 - h_t^2$.
   - Applies global L2-norm gradient clipping (`clip_norm=5.0`) to prevent exploding gradients across recurrent time steps.
3. **Numerical Gradient Verification (`verify_gradients`):**
   - Perturbs every scalar entry of `W_xh`, `W_hh`, `b_h`, `W_hy`, and `b_y` by $\epsilon = 10^{-6}$ to compute central finite differences $\frac{L(\theta + \epsilon) - L(\theta - \epsilon)}{2\epsilon}$.
   - Confirms analytical BPTT accuracy with relative errors below $10^{-7}$ across all parameter tensors.
4. **Spoken Digit MFCC Training & Evaluation:**
   - Trains a `64`-unit recurrent hidden layer for `35` epochs using mini-batch SGD (`batch_size=64`) with cosine learning-rate annealing (`INITIAL_LR=0.015`).
   - Evaluates test accuracy, per-digit precision/recall/F1 (`classification_report`), and a 10x10 `ConfusionMatrixDisplay`.
5. **Hidden-State Evolution Visualization:**
   - Plots a 3-panel diagnostic figure for a test utterance showing the input `(13 x 30)` MFCC spectrogram, the full `(64 x 30)` hidden-state activation heatmap $h_t$, and individual unit activation trajectories alongside the normalized RMS hidden-state norm $\|h_t\|_2 / \sqrt{H}$ over time.

## 4. Execution Instructions
1. Clone or download this repository.
2. Install required dependencies: `pip install numpy scipy librosa scikit-learn matplotlib`.
3. Open `DEL_5.ipynb` in Jupyter Notebook or JupyterLab.
4. Execute all cells sequentially to run the finite-difference gradient check, download/extract FSDD MFCC sequences, train the NumPy RNN, and render the diagnostic plots.

## 5. Learning Objectives
- Derive and implement forward propagation and Backpropagation Through Time (BPTT) from first principles in NumPy.
- Validate custom backpropagation code using central finite-difference numerical gradient checking.
- Transform raw variable-length speech waveforms into fixed-length standardized MFCC time-series tensors for sequence classification.
- Interpret temporal memory dynamics by visualizing hidden-state activation trajectories across time steps.

---

# Deep Learning Lab – Program 6 (`DEL_6.ipynb`)

## 1. Overview
This program investigates gated recurrent architectures, gradient pathology mitigation, and sequence padding-masking in **PyTorch**. First, it benchmarks **SimpleRNN (`nn.RNN`)**, **LSTM (`nn.LSTM`)**, and **GRU (`nn.GRU`)** on a synthetic long-range memory recall task. Second, it empirically analyzes **vanishing gradients** across time steps and **exploding gradients** with and without global L2-norm **gradient clipping**. Finally, it extends a sequence sentiment classifier on **IMDb** to **stacked** and **bidirectional** recurrent architectures using packed sequences and explicit boolean padding masks, comparing test accuracy, macro F1-score, trainable parameter count, and wall-clock training time.

## 2. Dataset Details
- **Dataset 1 — Synthetic Long-Range Memory Benchmark:**
  - `6,000` training and `1,500` test sequences of length `T = 40` over symbol vocabulary `{0..7}` plus end-of-sequence query token `8`, where the target class equals the initial symbol $x_0$ separated by `38` distractor steps.
- **Dataset 2 — IMDb Movie Review Sentiment (`stanfordnlp/imdb`):**
  - `12,000` training and `4,000` test binary-labeled reviews (`0`: Negative, `1`: Positive), tokenized into top `20,000` vocabulary terms (`<PAD>=0`, `<UNK>=1`) up to `MAX_REVIEW_LEN = 200`, dynamically padded per mini-batch via a custom `collate_fn`.
- **Hardware Target:** Automatically detects and utilizes NVIDIA CUDA GPU (`cuda`) when available, falling back seamlessly to CPU.

## 3. Detailed Experiments & Modules Covered
1. **Synthetic Memory Benchmark (`SimpleRNN` vs. `LSTM` vs. `GRU`):**
   - Evaluates single-layer `48`-unit recurrent models trained for `25` epochs (`Adam`, `lr=3e-3`) on retaining $x_0$ across a `40`-step distractor gap, contrasting `SimpleRNN` near-chance convergence (`~12.5%`) against constant error carousel / gated memory retention in `LSTM` and `GRU`.
2. **Vanishing & Exploding Gradient Analysis + Gradient Clipping:**
   - **Per-Timestep Gradient Flow:** Retains intermediate hidden-state gradients (`out.retain_grad()`) and plots normalized gradient magnitudes $\|\partial \mathcal{L} / \partial h_t\|_2 / \|\partial \mathcal{L} / \partial h_T\|_2$ on a log scale from $t = 40$ back to $t = 1$.
   - **Gradient Explosion & Clipping:** Initializes recurrent weights with spectral radius $> 1$ (`weight_hh_l0 * 1.6`) under high-rate SGD (`lr=0.05`) to compare unclipped gradient spikes against `nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
3. **Padding-Masked Sentiment Classifier (`MaskedSentimentRNN`):**
   - Uses `pack_padded_sequence(..., enforce_sorted=False)` and `pad_packed_sequence` so recurrent transitions skip `<PAD>` positions entirely.
   - Applies explicit boolean padding masks (`mask = padded_ids != 0`) to compute masked mean pooling and masked max pooling over valid tokens only, verified numerically (`max logit diff < 1e-6`) by appending `50` extra `<PAD>` tokens.
4. **Architecture Scaling Comparison (Performance, Parameters & Training Time):**
   - Benchmarks four configurations over `4` epochs (`embed_dim=128`, `hidden_dim=128`):
     - `1-Layer Uni-GRU (Masked)`
     - `1-Layer Uni-LSTM (Masked)`
     - `2-Layer Stacked BiGRU (Masked)`
     - `2-Layer Stacked BiLSTM (Masked)`
   - Compares Test Accuracy, Macro F1-Score, trainable parameter count, and total wall-clock training time in seconds.

## 4. Execution Instructions
1. Clone or download this repository.
2. Install required dependencies: `pip install torch numpy matplotlib datasets scikit-learn`.
3. Open `DEL_6.ipynb` in Jupyter Notebook or JupyterLab.
4. Execute all cells sequentially to run the synthetic memory comparison, gradient flow/clipping diagnostics, and IMDb masked sentiment benchmarks.

## 5. Learning Objectives
- Contrast memory retention across `SimpleRNN`, `LSTM`, and `GRU` architectures on long-horizon sequence dependencies.
- Diagnose vanishing and exploding gradient pathologies empirically and stabilize recurrent optimization with `clip_grad_norm_`.
- Implement strict padding invariance in variable-length NLP pipelines using `pack_padded_sequence` and boolean masking.
- Evaluate accuracy, parameter overhead, and runtime trade-offs when scaling from unidirectional single-layer RNNs to stacked bidirectional architectures.

---

## Author
**Sudheeptha (1BF24AI165)**  
Deep Learning Lab – Academic Project
