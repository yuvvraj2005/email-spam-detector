# Email Spam Detector

An end-to-end email spam classification application built using Python,
Scikit-learn, NLP and Streamlit.

## Features

- Classifies emails as spam or ham.
- TF-IDF text feature extraction.
- Multinomial Naive Bayes classifier.
- Prediction confidence and class probabilities.
- Accuracy, precision, recall and F1 evaluation.
- Confusion matrix visualization.
- Recent prediction history.

## Technology Stack

Python, Pandas, Scikit-learn, TF-IDF, Multinomial Naive Bayes,
Streamlit and Matplotlib.

## Dataset

Apache SpamAssassin Public Corpus:

https://spamassassin.apache.org/old/publiccorpus/

This project uses the easy_ham and spam_2 collections.

## Setup

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Download and extract the datasets as described below.

```bash
python prepare_dataset.py
python train.py
streamlit run app.py
```

## Dataset download

```bash
mkdir -p data/raw

curl -fL https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham.tar.bz2 -o data/raw/easy_ham.tar.bz2

curl -fL https://spamassassin.apache.org/old/publiccorpus/20050311_spam_2.tar.bz2 -o data/raw/spam.tar.bz2

tar -xjf data/raw/easy_ham.tar.bz2 -C data/raw/
tar -xjf data/raw/spam.tar.bz2 -C data/raw/
```

## Tests

```bash
pytest -q
```

## Disclaimer

This is an educational email-content classifier, not a production email
security gateway or a guaranteed phishing detection system.

## Model Performance

Evaluated on a held-out test set using an 80/20
train-test split.

| Metric | Result |
|---|---:|
| Accuracy | 98.29% |
| Spam Precision | 100.00% |
| Spam Recall | 95.09% |
| Spam F1-score | 97.49% |
| Total Emails | 3,797 |

Algorithm: Multinomial Naive Bayes

Feature extraction: TF-IDF

Dataset: Apache SpamAssassin Public Corpus.

Results are from one random test split and should not
be interpreted as guaranteed real-world performance.
