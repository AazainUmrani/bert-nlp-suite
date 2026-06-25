# NLP: Text Classification, Sentiment/Emotion Analysis & Question Answering

A three-part NLP project comparing classical and transformer-based approaches across three task families: binary text classification, sentiment/emotion analysis, and extractive question answering.

## Section 1 — Text Classification

Binary classification of short stories by country of origin, comparing three approaches of increasing complexity:

- **Word2Vec + Logistic Regression** — averaged GloVe word embeddings fed into a linear classifier.
- **Bare BERT + custom classification head** — BERT embeddings with a trained classification layer on top.
- **ModernBERT** (`AutoModelForSequenceClassification`) — full fine-tuning of a modern transformer encoder.

## Section 2 — Sentiment & Emotion Analysis

- Sentiment analysis restricted to the last sentence of each story (to test how much signal is concentrated near the conclusion).
- Full-text emotion analysis using a pretrained DistilRoBERTa emotion classifier.

## Section 3 — Question Answering

- Extracting answer character offsets from context passages.
- Zero-shot QA using an off-the-shelf SQuAD-trained model.
- Domain adaptation via fine-tuning a QA model on the project's own data.

## Tech stack

PyTorch, Hugging Face Transformers, gensim/GloVe embeddings, scikit-learn.

## Running it

The notebook was originally developed on Google Colab. To run locally, place the dataset at `data/stories_annotated.json` (the `data_path` variable at the top of Section 1 already points there) and run:

```bash
pip install -r requirements.txt
jupyter notebook text_classification_sentiment_qa.ipynb
```

> The dataset isn't included in this repo — supply your own annotated stories JSON in the same shape (text + country-of-origin label) to reproduce the results.

## References

Key papers and models referenced in the notebook include BERT (Devlin et al., 2019), TweetEval (Barbieri et al., 2020), TimeLMs (Loureiro et al., 2022), and Hugging Face's DistilRoBERTa emotion model (Hartmann, 2022) — full citations are in the notebook's References section.
