from gensim.models import Word2Vec, KeyedVectors

# my pretrained models (from wordEmbeddings.py)
cbow = Word2Vec.load("cbow_wiki.model").wv
sg = Word2Vec.load("skipgram_wiki.model").wv

# external pretrained models (download and convert to word2vec format first)
glove = KeyedVectors.load_word2vec_format("glove.6B.100d.word2vec.txt")
fasttext = KeyedVectors.load_word2vec_format("wiki-news-300d-1M.vec")

models = {
    "CBOW": cbow,
    "Skip-gram": sg,
    "GloVe": glove,
    "fastText": fasttext
}

# test words and analogy queries
similarity_words = ["piano", "doctor", "river"]
analogy_queries = [
    ("cherry", "Michigan", "Georgia"),
    ("king", "man", "woman")
]

# run similarity queries
for name, m in models.items():
    print(f"\n{name} Similaritys")
    for w in similarity_words:
        if w in m:
            print(f"\nTop words for '{w}':")
            print(m.most_similar(w, topn=10))
        else:
            print(f"\n'{w}' not in vocab.")

# run analogy queries
for name, m in models.items():
    print(f"\n{name} Analogies")
    for a, b, c in analogy_queries:
        if all(x in m for x in [a, b, c]):
            print(f"\n{a} - {b} + {c}:")
            print(m.most_similar(positive=[a, c], negative=[b], topn=10))
        else:
            print(f"\nAnalogy skipped (missing words).")
