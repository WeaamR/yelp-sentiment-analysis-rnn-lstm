# Sentiment Analysis on Yelp Polarity — Comparative Report

## 1. Objective

This project evaluates three text-classification approaches on the Yelp Polarity dataset:

1. TF-IDF with Logistic Regression
2. Simple RNN
3. LSTM

The main goal is to compare predictive quality, training behavior, class balance, computational cost, and the practical value of adding recurrent neural architecture complexity.

## 2. Dataset and Experimental Scope

The Yelp Polarity dataset contains binary sentiment labels:

- `0`: Negative
- `1`: Positive

A reproducible shuffled subset was selected with `SEED = 42`:

| Split | Selected Reviews | Reviews After Cleaning |
|---|---:|---:|
| Training | 100,000 | 99,997 |
| Testing | 20,000 | 20,000 |

Before cleaning, the selected training subset contained 50,209 Negative and 49,791 Positive reviews. The testing subset contained 10,011 Negative and 9,989 Positive reviews, showing that both subsets were well balanced.

## 3. Text Preprocessing

The same cleaned reviews were used across the traditional baseline and neural models. The pipeline:

1. Converted text to lowercase.
2. Replaced escaped whitespace characters.
3. Removed punctuation and special characters.
4. Removed underscores and repeated whitespace.
5. Removed samples that became empty after cleaning.
6. Learned the neural vocabulary from training text only.
7. Reused the training tokenizer for testing and interactive predictions.

### 3.1 Vocabulary Size

| Vocabulary Size | Token Coverage |
|---:|---:|
| 5,000 | 94.82% |
| 10,000 | 97.43% |
| 20,000 | 98.86% |
| 30,000 | 99.34% |
| 50,000 | 99.72% |

`VOCAB_SIZE = 20,000` was selected because it retained approximately 98.86% of token occurrences while avoiding the extra memory cost of much larger vocabularies.

### 3.2 Sequence Length

Training sequences had a median length of 100 tokens, a 90th percentile of 290, and a maximum of 1,042. `MAX_SEQUENCE_LENGTH = 300` was selected because it fully preserved about 90.74% of reviews and retained about 90.55% of all training tokens.

## 4. Models

### 4.1 TF-IDF + Logistic Regression

The baseline used 20,000 TF-IDF features, unigrams and bigrams, sublinear term frequency, and Logistic Regression with the `liblinear` solver.

### 4.2 Simple RNN

The Simple RNN architecture contained:

- Embedding layer: 20,000-word input vocabulary and 64-dimensional embeddings
- SimpleRNN layer: 64 units
- Dense output layer: one sigmoid unit

### 4.3 LSTM

The LSTM used the same embedding and output configuration as Simple RNN, replacing the recurrent layer with a 64-unit LSTM.

Both neural models used Adam, binary cross-entropy, batch size 128, a 20% validation split, a maximum of 10 epochs, and EarlyStopping with patience 3 and best-weight restoration.

## 5. Results

| Model | Test Accuracy | F1-score | Fitting Time | Best Epoch |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | **94.35%** | **94.34%** | **4.10 s** | — |
| Simple RNN | 91.29% | 91.40% | 111.37 s | 2 |
| LSTM | 92.85% | 92.90% | 79.14 s | 2 |

TF-IDF preparation took an additional 32.20 seconds. Neural tokenization and padding time was not measured separately.

## 6. Confusion Matrices

<table>
  <tr>
    <th>TF-IDF + Logistic Regression</th>
    <th>Simple RNN</th>
    <th>LSTM</th>
  </tr>
  <tr>
    <td><img src="../results/confusion_matrices/tfidf_logistic_regression.png" width="300"></td>
    <td><img src="../results/confusion_matrices/simple_rnn.png" width="300"></td>
    <td><img src="../results/confusion_matrices/lstm.png" width="300"></td>
  </tr>
</table>

The baseline achieved balanced Negative and Positive class performance. Simple RNN showed lower Negative recall and higher Positive recall, indicating a mild Positive-class bias. LSTM reduced this imbalance and improved both overall accuracy and F1-score.

## 7. Training Behavior

<table>
  <tr>
    <th>Simple RNN</th>
    <th>LSTM</th>
  </tr>
  <tr>
    <td><img src="../results/learning_curves/simple_rnn_training.png" width="460"></td>
    <td><img src="../results/learning_curves/lstm_training.png" width="460"></td>
  </tr>
</table>

### Simple RNN

Simple RNN reached its minimum validation loss at Epoch 2 and stopped after Epoch 5. Training accuracy continued increasing while validation loss worsened, showing overfitting and unstable generalization.

### LSTM

LSTM also reached its minimum validation loss at Epoch 2 and stopped after Epoch 5. Its gated memory mechanism produced better test generalization and more balanced class performance than Simple RNN.

LSTM improved over Simple RNN by 1.56 percentage points in accuracy and 1.50 percentage points in F1-score.

## 8. Example Predictions

Three Negative and three Positive test examples were evaluated. Both Simple RNN and LSTM correctly classified all six displayed examples. The saved prediction snippets are available in `results/predictions/example_predictions.csv`.

## 9. Interactive Prediction Demo

The notebook defines `predict_user_review(review)`. The function:

1. Applies the original cleaning function.
2. Reuses the trained tokenizer.
3. Pads and truncates with the original sequence settings.
4. Produces side-by-side RNN and LSTM labels and confidence scores.

For the saved example input, both models predicted Positive sentiment, with Simple RNN confidence of 85.59% and LSTM confidence of 67.34%.

## 10. Key Takeaway

LSTM handled the sequence-classification problem more effectively than Simple RNN and produced more balanced predictions. However, TF-IDF with Logistic Regression remained the most accurate model and the fastest to fit in this experiment.

The comparison shows that a more complex neural model is not automatically the best practical solution. Strong baselines, controlled settings, test-set metrics, class-level behavior, and computational cost should all be considered before selecting a final architecture.
