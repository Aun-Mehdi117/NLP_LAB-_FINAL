import html
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


def _ensure(resource, path):
    """Download an NLTK resource only if it is not already on this machine."""
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(resource, quiet=True)


_ensure("stopwords", "corpora/stopwords")
_ensure("wordnet", "corpora/wordnet")
_ensure("omw-1.4", "corpora/omw-1.4")

# Negation words are kept: "not good" and "good" have opposite sentiment.
NEGATIONS = {"no", "not", "nor", "never"}
stop_words = set(stopwords.words("english")) - NEGATIONS
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    text = html.unescape(str(text)).lower()                # &amp; -> &, lowercase
    text = text.replace("\u2019", "'")                     # curly apostrophes
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)     # URLs
    text = re.sub(r"@\w+", " ", text)                      # @mentions (airline and user names)
    text = re.sub(r"\bcan't\b", "can not", text)           # expand negative contractions
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"[^a-z\s]", " ", text)                  # punctuation, digits, symbols
    return " ".join(
        lemmatizer.lemmatize(w)
        for w in text.split()
        if w in NEGATIONS or (w not in stop_words and len(w) > 2)
    )
