# Noise-Aware scRNA + scATAC Integration

## 🧬 Overview

This project proposes a **noise-disentangled variational framework** for integrating multimodal single-cell data (scRNA-seq and scATAC-seq).

Unlike existing methods, the model explicitly separates:

* **Biological signal**
* **Cross-modal shared information**
* **Technical noise**

## 🚀 Key Features

* Variational Autoencoder (VAE) for each modality
* Explicit latent decomposition:

  * Z_bio (biological signal)
  * Z_noise (technical noise)
* Cross-modal alignment between RNA and ATAC
* Modality-specific reconstruction:

  * RNA → Negative Binomial
  * ATAC → Bernoulli

## 🧠 Architecture

Pipeline:

1. Preprocess RNA and ATAC data
2. Encode into latent space (VAE)
3. Decompose latent into biological + noise
4. Align biological representations
5. Reconstruct modalities

## 📊 Evaluation

* Clustering (ARI, NMI)
* Batch correction (LISI, kBET)
* Reconstruction quality
* Cross-modal alignment

## 🛠️ Tech Stack

* Python
* PyTorch
* Scanpy
* NumPy / Pandas

## 📁 Project Structure

See `src/` for model and training pipeline.

## 🚧 Status

Work in progress – building core model and evaluation pipeline.

## 👩‍💻 Author

Sravya Sri Mallampalli
Final Year B.Tech CSE | Bioinformatics & AI
