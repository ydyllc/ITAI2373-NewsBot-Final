from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

class TopicDiscoveryEngine:
    def __init__(self, n_topics=6, seed=42):
        self.n_topics = n_topics
        self.vectorizers = {"lda": CountVectorizer(stop_words="english", min_df=2, max_df=.95,max_features=5000),
                            "nmf": TfidfVectorizer(stop_words="english", min_df=2, max_df=.95,max_features=5000)}
        self.models = {"lda": LatentDirichletAllocation(n_components=n_topics, random_state=seed, max_iter=4,learning_method="online",batch_size=256),
                       "nmf": NMF(n_components=n_topics, random_state=seed, max_iter=150,init="nndsvda")}
        self.clusterer = KMeans(n_clusters=n_topics, random_state=seed, n_init=10)
    def fit(self, documents):
        self.distributions = {}
        for method, model in self.models.items():
            X = self.vectorizers[method].fit_transform(documents)
            self.distributions[method] = normalize(model.fit_transform(X), norm="l1")
        self.clusterer.fit(self.distributions["lda"])
        return self
    def words(self, method, top_n=10):
        names = self.vectorizers[method].get_feature_names_out()
        return [[str(names[i]) for i in row.argsort()[-top_n:][::-1]] for row in self.models[method].components_]
    def transform(self, text, method="lda"):
        X = self.vectorizers[method].transform([text])
        if not X.nnz:
            return None
        weights = normalize(self.models[method].transform(X), norm="l1")[0]
        return weights.tolist()
