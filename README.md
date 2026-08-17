# Yelp Sentiment Analysis with RNN and LSTM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/WeaamR/yelp-sentiment-analysis-rnn-lstm/blob/main/notebook.ipynb)

This project compares three approaches to binary sentiment classification on the Yelp Polarity dataset:

- TF-IDF with Logistic Regression
- Simple Recurrent Neural Network (Simple RNN)
- Long Short-Term Memory network (LSTM)

The experiment uses a shared, controlled preprocessing pipeline and evaluates each model with accuracy, F1-score, confusion matrices, training behavior, example predictions, and fitting time.

## Project Objectives

- Establish a strong traditional machine-learning baseline before training neural models.
- Compare Simple RNN and LSTM under the same preprocessing and training settings.
- Study vocabulary coverage and sequence-length retention instead of selecting arbitrary preprocessing limits.
- Examine overfitting, class balance, convergence, and the trade-off between complexity and predictive performance.
- Provide an interactive function for classifying new user-written reviews.

## Dataset

The project uses the [Yelp Polarity dataset](https://huggingface.co/datasets/fancyzhx/yelp_polarity) from Hugging Face.

The saved experiment uses a reproducible shuffled subset:

| Split | Selected Reviews | Reviews After Cleaning |
|---|---:|---:|
| Training | 100,000 | 99,997 |
| Testing | 20,000 | 20,000 |

The dataset is downloaded automatically when the notebook runs and is not stored in this repository.

## Experimental Setup

| Setting | Value |
|---|---:|
| Random seed | 42 |
| Vocabulary size | 20,000 |
| Maximum sequence length | 300 tokens |
| Embedding dimension | 64 |
| Recurrent units | 64 |
| Batch size | 128 |
| Maximum epochs | 10 |
| Validation split | 20% |
| EarlyStopping patience | 3 epochs |

The selected vocabulary covers approximately `98.86%` of training-token occurrences. A maximum length of `300` completely preserves about `90.74%` of reviews and retains about `90.55%` of all training tokens.

## Repository Structure

```text
yelp-sentiment-analysis-rnn-lstm/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── notebook.ipynb
├── assignment/
│   └── Task_Sentiment_Analysis.md
├── data/
│   └── README.md
├── results/
│   ├── metrics/
│   │   └── model_comparison.csv
│   ├── confusion_matrices/
│   │   ├── tfidf_logistic_regression.png
│   │   ├── simple_rnn.png
│   │   └── lstm.png
│   ├── learning_curves/
│   │   ├── simple_rnn_training.png
│   │   └── lstm_training.png
│   └── predictions/
│       └── example_predictions.csv
└── submission/
    └── Sentiment_Analysis_Report.md
```

## Workflow

1. Load and inspect the Yelp Polarity dataset.
2. Select reproducible training and testing subsets.
3. Clean review text and remove empty cleaned samples.
4. Analyze vocabulary coverage and sequence-length retention.
5. Train the TF-IDF + Logistic Regression baseline.
6. Train Simple RNN and LSTM models using shared settings.
7. Evaluate all models on the untouched test subset.
8. Compare accuracy, F1-score, fitting time, confusion matrices, and learning curves.
9. Test both neural models on new user input.

## Results

| Model | Test Accuracy | F1-score | Fitting Time | Best Epoch |
|---|---:|---:|---:|---:|
| TF-IDF + Logistic Regression | **94.35%** | **94.34%** | **4.10 s** | — |
| Simple RNN | 91.29% | 91.40% | 111.37 s | 2 |
| LSTM | 92.85% | 92.90% | 79.14 s | 2 |

TF-IDF preparation required an additional `32.20` seconds. Neural preprocessing time was not measured separately.

### Confusion Matrices

<table>
  <tr>
    <th>TF-IDF + Logistic Regression</th>
    <th>Simple RNN</th>
    <th>LSTM</th>
  </tr>
  <tr>
    <td><img src="results/confusion_matrices/tfidf_logistic_regression.png" width="300"></td>
    <td><img src="results/confusion_matrices/simple_rnn.png" width="300"></td>
    <td><img src="results/confusion_matrices/lstm.png" width="300"></td>
  </tr>
</table>

### Neural Training Behavior

<table>
  <tr>
    <th>Simple RNN</th>
    <th>LSTM</th>
  </tr>
  <tr>
    <td><img src="results/learning_curves/simple_rnn_training.png" width="460"></td>
    <td><img src="results/learning_curves/lstm_training.png" width="460"></td>
  </tr>
</table>

## Key Findings

- TF-IDF with Logistic Regression achieved the strongest test performance and the shortest model-fitting time.
- LSTM improved over Simple RNN by `1.56` percentage points in accuracy and `1.50` percentage points in F1-score.
- Both neural models reached their lowest validation loss at Epoch 2 and stopped after Epoch 5.
- Simple RNN showed stronger instability and a greater tendency toward positive-class bias.
- LSTM produced more balanced class performance, but its added complexity did not outperform the traditional baseline.
- The result demonstrates why a strong baseline is essential before deciding whether a more complex neural architecture is worthwhile.

## How to Run

### Google Colab

Open `notebook.ipynb` using the Colab badge at the top of this README, select a runtime, and run all cells in order.

### Local Environment

```bash
git clone https://github.com/WeaamR/yelp-sentiment-analysis-rnn-lstm.git
cd yelp-sentiment-analysis-rnn-lstm

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

The Yelp dataset download is relatively large, so the first execution may take additional time and disk space.

## Technologies Used

- Python
- TensorFlow / Keras
- Scikit-learn
- Hugging Face Datasets
- NumPy and Pandas
- Matplotlib and Seaborn
- Google Colab / Jupyter Notebook

## Reproducibility Notes

- Random seeds are fixed at `42`.
- Training and testing subsets are shuffled using the same seed.
- Text vocabulary is learned from training data only.
- The test subset remains untouched during model fitting.
- Timing depends on hardware and runtime conditions; the saved values describe this specific run.

## License

The project code is released under the MIT License. The Yelp Polarity dataset remains subject to the terms and attribution provided on its Hugging Face dataset page.
