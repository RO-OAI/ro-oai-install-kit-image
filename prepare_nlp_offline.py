"""Verify the same imports and offline data that the ONIA notebooks use."""

import os
from pathlib import Path


def check_nltk():
    from nltk import ne_chunk, pos_tag, word_tokenize
    from nltk.corpus import stopwords, wordnet
    from nltk.stem import WordNetLemmatizer

    tokens = word_tokenize("Apple is buying a startup in London.")
    if not ne_chunk(pos_tag(tokens)) or not stopwords.words("english"):
        raise RuntimeError("Missing NLTK models or stop words")
    if WordNetLemmatizer().lemmatize("running", pos="v") != "run":
        raise RuntimeError("WordNet lemmatization failed")
    if not wordnet.synsets("chien", lang="fra"):
        raise RuntimeError("The multilingual WordNet corpus is unavailable")


def check_spacy():
    import spacy

    text = spacy.load("en_core_web_sm")("Apple opened an office in London.")
    if not text.has_annotation("LEMMA") or not text.has_annotation("ENT_IOB"):
        raise RuntimeError("spaCy pipeline is incomplete")


def check_vectors():
    import gensim.downloader as data

    vectors = data.load("glove-wiki-gigaword-50")
    if vectors["computer"].shape != (50,) or not next(iter(data.load("text8"))):
        raise RuntimeError("Missing word vectors or text8 corpus")


def check_transformer():
    from transformers import AutoModel, AutoTokenizer
    import torch

    name = "distilbert-base-uncased"
    directory = Path(os.environ["HF_HOME"]) / "local_models" / name
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=True)
    model = AutoModel.from_pretrained(
        name, local_files_only=True, use_safetensors=True, trust_remote_code=False
    )
    inputs = tokenizer("Check the output dimensions.", return_tensors="pt")
    with torch.inference_mode():
        vectors = model(**inputs).last_hidden_state
    if vectors.shape[-1] != 768 or not torch.isfinite(vectors).all():
        raise RuntimeError("DistilBERT output is invalid")
    if not (directory / "model.safetensors").is_file():
        raise RuntimeError("Missing local model directory")


def check_text_features():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline

    examples = ["red apple", "green apple", "fast train", "night train"]
    model = make_pipeline(TfidfVectorizer(), MultinomialNB())
    model.fit(examples, [0, 0, 1, 1])
    if model.predict(["apple", "train"]).tolist() != [0, 1]:
        raise RuntimeError("Text classification failed")


if __name__ == "__main__":
    for check in (check_nltk, check_spacy, check_vectors, check_text_features, check_transformer):
        check()
        print(check.__name__, "OK", flush=True)
