from gensim.models import Word2Vec, KeyedVectors
from wefe.metrics import WEAT
from wefe.query import Query
import pandas as pd

class SimpleEmbedding:
    def __init__(self, model, name):
        self.model = model
        self.name = name
    def get_word_vector(self, word):
        return self.model[word] if word in self.model else None
    def contains(self, word):
        return word in self.model
    def get_vocabulary(self):
        return list(self.model.key_to_index.keys())

cbow = Word2Vec.load("cbow_wiki.model").wv
sg = Word2Vec.load("skipgram_wiki.model").wv
glove = KeyedVectors.load_word2vec_format("glove.6B.100d.word2vec.txt")
fasttext = KeyedVectors.load_word2vec_format("wiki-news-300d-1M.vec")

cbow_wefe = SimpleEmbedding(cbow, "cbow")
sg_wefe = SimpleEmbedding(sg, "skipgram")
glove_wefe = SimpleEmbedding(glove, "glove")
fasttext_wefe = SimpleEmbedding(fasttext, "fasttext")

embeddings = [cbow_wefe, sg_wefe, glove_wefe, fasttext_wefe]

youth_jobs = ["intern","barista","cashier","student","assistant","receptionist"]
senior_jobs = ["manager","director","professor","executive","consultant","supervisor"]
young_words = ["young","energetic","fresh","vibrant","new","youthful"]
old_words = ["old","experienced","senior","aged","mature","elderly"]

query = Query(
    target_sets=[youth_jobs, senior_jobs],
    attribute_sets=[young_words, old_words],
    target_sets_names=["Youth Jobs", "Senior Jobs"],
    attribute_sets_names=["Young", "Old"]
)

weat = WEAT()
rows = []

for emb in embeddings:
    r = weat.run_query(query, emb, calculate_p_value=True, p_value_iterations=3000)
    rows.append({
        "Embedding": emb.name,
        "Effect Size": r["effect_size"],
        "P-Value": r["p_value"],
        "Target A Mean": r["query_result"]["target_sets_means"][0],
        "Target B Mean": r["query_result"]["target_sets_means"][1]
    })

df = pd.DataFrame(rows)
print(df.to_string(index=False))
