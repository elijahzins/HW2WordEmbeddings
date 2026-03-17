import re
from datasets import load_dataset
from gensim.models import Word2Vec

# clean
def normalize(t):
    t = t.lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

# tokenize
def tokenize(t):
    return normalize(t).split()

# load
print("Loading dataset")
ds = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train")

# corpus
print("Tokenizing")
corpus = [tokenize(x["text"]) for x in ds]

# cbow
print("Training CBOW")
cbow = Word2Vec(
    sentences=corpus,
    vector_size=100,
    window=5,
    min_count=5,
    workers=4,
    sg=0
)
cbow.save("cbow_wiki.model")

# skipgram
print("Training Skip-gram")
sg = Word2Vec(
    sentences=corpus,
    vector_size=100,
    window=5,
    min_count=5,
    workers=4,
    sg=1
)
sg.save("skipgram_wiki.model")

print("Done.")
