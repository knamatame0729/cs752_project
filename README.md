# CS752 VLA

## Setup

```bash
conda create -n CS752 python=3.11 -y
conda activate CS752
pip install -r requirements.txt
```

## Data collection

```bash
python -m scripts.collect_data
```

## Training

```bash
python -m scripts.train --network cnn_concat
```

`--network`: `cnn_concat`, `cnn_film`, `vit_vla`, `convstem_vit`, `gru_history`, `gru_chunk`, `gru_diffusion`

## Evaluation

```bash
python -m scripts.evaluate --network cnn_concat
```
