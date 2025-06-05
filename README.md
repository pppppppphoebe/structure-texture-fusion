## Setup

We implement our method based on the [diffusers](https://github.com/huggingface/diffusers) code base.  
The code runs on **Python 3.10.13** with **PyTorch 2.0.1**. A Conda environment is highly recommended.

Install dependencies with:

```shell
pip install -r requirements.txt
```

---

## Inference Options

We provide two modes for inference: **single image generation** and **batch generation**.

### 🔹 1. Single Image Generation

To generate a single fused logo result:

1. Edit `config_main.py` and specify:
   - The **logo image path**
   - The **mask image path**
   - The **texture image path**
   - The **output directory**

2. Run the following command:

```shell
python main.py
```

This will generate one result using the specified configuration.

---

### 🔹 2. Multiple Image Generation (Logo-Texture Pairs)

To generate multiple results by iterating over multiple logo-texture pairs:

1. Edit `config_main_all.py` and specify:
   - The **folder path** for logo images
   - The **folder path** for texture images
   - The **output directory**

2. Run the following command:

```shell
python main_all.py
```

This will loop over all defined image pairs and generate the results one by one.