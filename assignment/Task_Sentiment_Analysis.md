# Task — Sentiment Analysis with RNN and LSTM

## Dataset

Use the [Yelp Polarity dataset](https://huggingface.co/datasets/fancyzhx/yelp_polarity) from Hugging Face:

```python
from datasets import load_dataset

dataset = load_dataset("fancyzhx/yelp_polarity")
```

The dataset provides ready-to-use training and testing splits with review text and binary sentiment labels.

## Objective

Build and compare sequential neural models for sentiment classification:

- Simple RNN
- LSTM

The models must predict whether a Yelp review expresses Negative or Positive sentiment. Their performance and training behavior should be compared under identical preprocessing and training settings.

## Experiments

### Experiment 1 — TF-IDF + Logistic Regression

Establish a traditional machine-learning baseline:

- Convert cleaned reviews to TF-IDF features.
- Train a Logistic Regression classifier.
- Evaluate on the same testing subset used for the neural models.
- Report accuracy, F1-score, confusion matrix, and fitting time.

### Experiment 2 — Simple RNN

Suggested architecture:

- Embedding layer
- SimpleRNN layer with 32–64 units
- Dense output layer with sigmoid activation

Use Adam, binary cross-entropy, and a validation split during training.

### Experiment 3 — LSTM

Suggested architecture:

- Embedding layer
- LSTM layer with 64–128 units
- Dense output layer with sigmoid activation

Use the same preprocessing and training setup as Simple RNN to maintain experimental consistency.

## Shared Preprocessing

- Load and inspect the dataset.
- Normalize review text to lowercase.
- Remove punctuation and unnecessary whitespace.
- Learn the vocabulary from the training data only.
- Convert text to integer sequences.
- Pad or truncate sequences to a fixed length.
- Keep binary labels encoded as `0` and `1`.

## Evaluation Requirements

For every model, report:

- Test accuracy
- F1-score
- Confusion matrix
- Training or fitting time
- Relevant training behavior and limitations

Include a final comparison table and explain the trade-off between predictive performance, training speed, and model complexity.

## User Input Prediction Demo

After training Simple RNN and LSTM:

1. Accept a new review sentence from the user.
2. Apply the same cleaning, tokenizer, padding, and truncation settings.
3. Predict sentiment with both neural models.
4. Display the predicted label and confidence side by side.

## Deliverables

- One complete notebook containing preprocessing, training, evaluation, comparison, and the interactive demo.
- Saved learning curves and confusion matrices.
- A model-comparison table.
- Example predictions.
- A written analysis explaining the results and key learning outcomes.
