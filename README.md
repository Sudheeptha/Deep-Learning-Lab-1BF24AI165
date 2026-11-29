# Deep Learning Lab – Self-Learning Programs (Continuous Evaluation)

**Student Name:** Sudheeptha  
**USN:** 1BF24AI165  
**Repository:** Deep-Learning-Lab-1BF24AI165  

---

## Repository Overview
This repository contains my comprehensive Deep Learning Self-Learning Lab Programs (`Program_01.ipynb` and `DEL_2.ipynb`) developed as part of the Continuous Evaluation coursework. Implemented in Python using PyTorch, NumPy, and the Hugging Face ecosystem, these notebooks progress from foundational neural network optimization and regularization on grayscale clothing images to spatial convolution mechanics from scratch and Convolutional Neural Networks (CNNs) on multi-channel color imagery.

---

## Technologies & Libraries Used
- **Programming Language:** Python 3
- **Deep Learning Frameworks:** PyTorch (`torch`), Torchvision (`torchvision`)
- **Scientific Computing:** NumPy (`numpy`)
- **Open-Source AI Ecosystem:** Hugging Face (`datasets`, `huggingface_hub`)
- **Data Manipulation & Visualization:** Pandas (`pandas`), Matplotlib (`matplotlib`)
- **Development Environment:** Jupyter Notebook / JupyterLab

---

## Repository Structure
- `Program_01.ipynb` — Lab Program 1: Gradient Descent, Optimizers, Regularization & Residual MLP
- `DEL_2.ipynb` — Lab Program 2: Hugging Face Hub, NumPy Conv/Pool & CIFAR-10 CNN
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

## Author
**Sudheeptha (1BF24AI165)**  
Deep Learning Lab – Academic Project
