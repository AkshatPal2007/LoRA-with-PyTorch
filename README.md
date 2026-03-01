# LoRA with PyTorch: From Scratch Implementation & Intuition

This repository contains an end-to-step implementation of **Low-Rank Adaptation (LoRA)** built completely from scratch using PyTorch. Through a practical text classification task, the notebook explores both the underlying mathematical intuition of low-rank matrices and the practical engineering steps to fine-tune a model using LoRA.

## 🧠 What is LoRA? (Conceptual Overview)

Large neural networks have massive weight matrices. Fine-tuning them for specific tasks is computationally expensive and requires saving essentially a whole new copy of the model. 

**Low-Rank Adaptation (LoRA)** solves this by freezing the original pre-trained weights ($W_0$) and injecting trainable rank decomposition matrices ($A$ and $B$) into specific layers.

Instead of updating $W_0$ to $W_0 + \Delta W$, LoRA approximates the update as $\Delta W = B \cdot A$, where $B$ and $A$ are low-rank matrices. For a layer with dimension $d \times k$, instead of updating $d \times k$ parameters, LoRA only updates $d \times r + r \times k$ parameters (where rank $r \ll \min(d, k)$). 

**Benefits:**
* Drastically reduces the number of trainable parameters.
* Lowers memory and storage requirements.
* Fast to train while maintaining performance close to full fine-tuning.

## 🚀 Project Overview

The core of this project is walked through in [`LoRA_with_Torch.ipynb`](LoRA_with_Torch.ipynb). It includes:

1. **Dataset & Preprocessing:** 
   * Fetches and prepares the **IMDB Movie Reviews** dataset for sentiment analysis.
   * Utilizes pre-trained **GloVe embeddings** (`glove-wiki-gigaword-100`) as the underlying word representations.

2. **Base Model Pre-training:**
   * Constructs a custom, lightweight PyTorch `TextClassifier` (Embedding $\rightarrow$ Mean Pooling $\rightarrow$ Linear $\rightarrow$ ReLU $\rightarrow$ Output Linear).
   * Trains it on the IMDB dataset and saves the full base weights (`model_imdb_freeze_true2.pth`).

3. **Linear Algebra & Matrix Intuition:**
   * Uses `sympy`, `numpy`, and 3D plots via `matplotlib` to visually and mathematically demonstrate what "Rank" and "Subspaces" mean in linear algebra. This helps build an intuition for how information can be heavily compressed into lower-rank spaces before diving into the LoRA code.

4. **Building LoRA from Scratch:**
   * Defines a custom `LoRALayer` that instantiates matrix $A$ (random initialization) and matrix $B$ (zero initialization), scaled by an $\alpha$ parameter.
   * Creates a `LinearWithLoRA` wrapper module to combine the frozen linear layer's output with the low-rank adaptation layer.

5. **Fine-Tuning with LoRA:**
   * The base model is loaded, and its parameters are completely frozen (`requires_grad = False`).
   * The first linear layer (`fc1`) is swapped with our newly minted `LinearWithLoRA` module.
   * The output layer is swapped out.
   * The model undergoes training *only computing gradients for the thin matrices A, B, and the output layer*. 
   
6. **Adapter Saving and Loading:**
   * Highlights the disk-space magic of LoRA by isolating and saving **only the LoRA adapter parts**: `A.pth`, `B.pth`, `alfa_.pth`, and the new classification head (`out_layer.pth`).
   * Recreates the model state by loading the frozen base model + tiny modular weights, then evaluating a test review successfully.

## 📁 Repository Structure

* **`LoRA_with_Torch.ipynb`**: The main Jupyter Notebook featuring code, math, and visualization.
* **`model_imdb_freeze_true2.pth`**: The saved weights of the base/initial pre-trained model.
* **`model_lora_final2.pth`**: The full checkpoint of the model after LoRA adaptation.
* **`A.pth`**, **`B.pth`**, **`alfa_.pth`**: The extracted, highly compressed parameter matrices specific to the LoRA layer adapter.
* **`out_layer.pth`**: The fine-tuned classification head for the specific task.

## 🛠 Prerequisites

To run the notebook, you will need:
- PyTorch
- HuggingFace `transformers` (used for `bert-base-uncased` tokenization)
- `gensim` (for GloVe embeddings)
- `sympy`, `scipy`, `matplotlib` (for linear algebra visuals)
- `tqdm`, `pandas`, `numpy`

## 💡 Key Takeaway
This repository proves you don't need a huge, complex LLM library to understand and implement LoRA. By building the `A` and `B` matrix injections yourself, you can physically see how the parameter count shrinks and why adapters are so easy to swap, save, and deploy!