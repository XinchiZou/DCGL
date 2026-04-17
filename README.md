# DCGL: Dual-Channel Graph Learning with Large Language Models for Knowledge-Aware Recommendation

🎉🎉🎉We are thrilled to share that this paper has been accepted to SIGIR 2026! 

## Model Overview
![DCGL model overview](assets/model_architecture.png)

## Environment Configuration
```bash
# Create conda environment
conda create -n dcgl python=3.9
conda activate dcgl
pip install -r requirements.txt
```

## Dataset Preparation
The processed interaction and knowledge-graph files are already included in this repository. You only need to download the released embedding files from [Google Drive](https://drive.google.com/drive/folders/1ZwTsgnRn53_kSqIYuYcas2JV7e6j5UDx?usp=drive_link) and place them in the corresponding dataset directory:

- `data/<dataset_name>/embeddings_simcse_kg_user.pt`
- `data/<dataset_name>/embeddings_simcse_kg.pt`

The dataset directory should look like this:
```text
./data/
  book-crossing/
    train.txt
    test.txt
    kg_final.txt
    item_interaction_counts_sorted.json
    user_interaction_counts_sorted.json
    embeddings_simcse_kg_user.pt
    embeddings_simcse_kg.pt

  amazon-book/
    ...

  dbbook2014/
    ...

  ml1m/
    ...
```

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
