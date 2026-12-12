# Fake News Detection with an RNN

A text-classification baseline using a recurrent neural network (Embedding + Bidirectional LSTM). It is a research/learning project, not a fact-checking authority. Predictions should be reviewed against primary sources.

## Dataset
Use a licensed, documented CSV with columns `text,label`; labels must be consistently encoded. Place it at `data/news.csv`. Do not commit the dataset.

## Run
```bash
pip install -r requirements.txt
python -m src.train --csv data/news.csv --epochs 5
python -m src.predict --text "Example article text"
```
The training script creates a stratified train/test split and prints metrics on the held-out portion.
