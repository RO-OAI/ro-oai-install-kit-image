"""Read the text8 dataset from the offline Gensim cache."""
from pathlib import Path


def load_data():
    from gensim.models.word2vec import Text8Corpus

    return Text8Corpus(str(Path(__file__).with_name("text8.gz")))
