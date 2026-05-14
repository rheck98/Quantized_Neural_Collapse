# Quantized_Neural_Collapse

This repository contains a modularized code base for examining the neural collapse phenomenon in parallel with quantization-aware training. **The current version is primarily compatible with ResNet style networks, but the code is modular enough that this can be generalized!** Logging is done via weights and biases, and experiments are controlled from a config file. The neural collapse and quantization pieces are separate and therefore can also be analyzed separately.

Capabilities:

*Quantization-Aware Training (fake quantization in the forward pass, straight through estimator (STE) in the backwards pass) supported for any number of bits. This is a major advantage over built-in quantization in PyTorch, which only supports 8 bits.

*Flexibility in type of quantization: weights-only vs activations also, mixed-precision

*Epoch by epoch tracking of Neural Collapse metrics 1-4, plus a custom model wrapper that extracts the feature layer separately for further geometric analysis


## Installation

Clone the repository and navigate into it:

```bash
git clone https://github.com/aielte-research/Quantized_Neural_Collapse.git
cd Quantized_Neural_Collapse
```

All required packages can be installed via the requirements.txt file (the following snippet is for a virtual environment)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The repository contains an example config file (config.example.yaml) which shows the structure of a config file for this repository, along with some suggestions/hints if modifying different aspects. To run the code with a given config.yaml file (note that this assumes that the file is in the configs/ folder!):

```bash
python train_model.py --config "config.yaml"
```






