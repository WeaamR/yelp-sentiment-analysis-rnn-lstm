# Dataset

This project uses the [Yelp Polarity dataset](https://huggingface.co/datasets/fancyzhx/yelp_polarity) through the Hugging Face `datasets` library.

The dataset is intentionally not committed to this repository. It is downloaded and cached automatically when the notebook runs:

```python
from datasets import load_dataset

dataset = load_dataset("fancyzhx/yelp_polarity")
```

## Saved Experiment Subset

- Training reviews selected before cleaning: `100,000`
- Training reviews after cleaning: `99,997`
- Testing reviews: `20,000`
- Shuffle seed: `42`

Do not manually place the full downloaded dataset in this directory. The repository `.gitignore` keeps local dataset files and caches out of version control.
