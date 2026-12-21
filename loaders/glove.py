"""Read the glove dataset from the offline Gensim cache."""
from pathlib import Path


def load_data():
    from gensim.models import KeyedVectors

    path = Path(__file__).with_name("glove-wiki-gigaword-50.gz")
    return KeyedVectors.load_word2vec_format(str(path))
