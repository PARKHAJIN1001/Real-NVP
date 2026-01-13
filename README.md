# Real NVP Tutorial

PyTorch implementation of Real NVP (Real-valued Non-Volume Preserving) for 2D density estimation.

## Environment
- Python 3.10.12
- PyTorch 2.9.1+cu130

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1) Moon dataset training
Train on the two-moons dataset and visualize latent vs observed samples.
```bash
python scripts/train_moon.py
```

### 2) Potential energy training
Train using one of four potential energy functions (U1-U4).
```bash
python scripts/train_potential.py --potential_index 1
```

### 3) Jupyter notebook
Interactive walkthrough of the Real NVP approach.
```bash
jupyter notebook notebooks/Real_NVP_Tutorial.ipynb
```

## Project Structure

```
real-nvp/
├── README.md
├── requirements.txt
├── notebooks/
│   └── Real_NVP_Tutorial.ipynb
├── src/
│   ├── __init__.py
│   ├── models.py
│   └── utils.py
└── scripts/
    ├── train_moon.py
    └── train_potential.py
```

## References
- Dinh et al., "Density estimation using Real NVP", ICLR 2017
