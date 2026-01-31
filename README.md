# DCGL: Dual-Channel Graph Learning with Large Language Models for Knowledge-Aware Recommendation

## Environment Configuration
```bash
# Create conda environment
conda create -n dcgl python=3.9
conda activate dcgl
pip install -r requirements.txt
```

## Dataset Preparation
We provide processed dataset files with the following structure:
```
./data/
├── book-crossing/
│   ├── train.txt
│   ├── test.txt
│   ├── kg_final.txt
│   ├── item_interaction_counts_sorted.json
│   └── user_interaction_counts_sorted.json

├── amazon-book/
│   ├── [...]
└── [...]
```

*Note: Entity embeddings (`entity_embeddings.npy`) will be released upon paper acceptance, as they are excluded for blind review purposes due to their large size.*

## Running DCGL
Execute with dataset-specific optimal parameters:

### Book-Crossing
```bash
python run_dcgl.py \
    --cl_weight 0.05 \
    --alpha 0.03 \
    --beta 70 \
    --mu 0.4 \
    --dataset book-crossing \
```

### Amazon-Book
```bash
python run_dcgl.py \
    --cl_weight 0.06 \
    --alpha 0.01 \
    --beta 50 \
    --mu 0.4 \
    --dataset amazon-book \
```

### DBbook2014
```bash
python run_dcgl.py \
    --cl_weight 0.05 \
    --alpha 0.03 \
    --beta 70 \
    --mu 0.1 \
    --dataset dbbook2014
```

### MovieLens-1M
```bash
python run_dcgl.py \
    --cl_weight 0.04 \
    --alpha 0.02 \
    --beta 40 \
    --mu 0.1 \
    --dataset ml1m
```
