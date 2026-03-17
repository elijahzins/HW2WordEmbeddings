import numpy as np
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from gensim.models import KeyedVectors

data = fetch_20newsgroups(subset='all',
                          categories=['rec.sport.hockey', 'sci.med'],
                          remove=('headers', 'footers', 'quotes'))

X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)

tfidf = TfidfVectorizer(max_features=5000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

clf_A = LogisticRegression(max_iter=2000)
clf_A.fit(X_train_tfidf, y_train)
pred_A = clf_A.predict(X_test_tfidf)
acc_A = accuracy_score(y_test, pred_A)
print("Model A Accuracy:", acc_A)

emb = KeyedVectors.load_word2vec_format("wiki-news-300d-1M.vec")

def avg_embedding(doc):
    words = [w for w in doc.lower().split() if w in emb]
    if len(words) == 0:
        return np.zeros(emb.vector_size)
    return np.mean(emb[words], axis=0)

X_train_emb = np.vstack([avg_embedding(doc) for doc in X_train])
X_test_emb = np.vstack([avg_embedding(doc) for doc in X_test])

clf_B = LogisticRegression(max_iter=2000)
clf_B.fit(X_train_emb, y_train)
pred_B = clf_B.predict(X_test_emb)
acc_B = accuracy_score(y_test, pred_B)
print("Model B Accuracy:", acc_B)