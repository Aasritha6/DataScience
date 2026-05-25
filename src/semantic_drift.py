"""
semantic_drift.py
Simulates and detects semantic drift in financial narratives.
In production, this would use real NLP on news/social media.
Here we synthesize realistic semantic signals that correlate with market stress.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')


NARRATIVE_TEMPLATES = {
    'calm': [
        "markets steady as investors assess earnings reports",
        "stocks edge higher on economic optimism",
        "federal reserve signals gradual policy approach",
        "corporate profits exceed analyst expectations",
        "trade volumes remain moderate across exchanges",
        "investors rotate into defensive sectors cautiously",
        "bond yields stable amid inflation data",
        "merger activity signals corporate confidence",
        "commodity prices reflect balanced supply demand",
        "technology sector leads broad market gains"
    ],
    'stress': [
        "markets tumble as recession fears intensify",
        "investors flee risk assets amid uncertainty",
        "credit spreads widen sharply on default concerns",
        "liquidity dries up in secondary markets",
        "hedge funds forced to unwind leveraged positions",
        "central bank intervention fails to calm nerves",
        "contagion spreads across emerging market currencies",
        "systemic risk elevated in banking sector",
        "volatility spikes trigger automatic selling programs",
        "safe haven assets surge as panic sets in"
    ],
    'recovery': [
        "markets bounce back from oversold conditions",
        "bargain hunters emerge after steep declines",
        "policy makers announce coordinated stimulus measures",
        "economic data shows signs of stabilization",
        "short covering fuels sharp rebound in equities",
        "credit markets reopen as confidence returns",
        "v shaped recovery hopes lift sentiment",
        "defensive positioning unwinds across portfolios",
        "growth stocks recover lost ground rapidly",
        "fiscal support measures exceed market expectations"
    ]
}

SEMANTIC_DIMENSIONS = {
    'uncertainty': ['uncertainty', 'unknown', 'unpredictable', 'volatile', 'chaotic', 'erratic'],
    'fear': ['panic', 'crash', 'collapse', 'crisis', 'meltdown', 'disaster', 'catastrophe'],
    'optimism': ['growth', 'expansion', 'boom', 'prosperity', 'recovery', 'rally', 'surge'],
    'caution': ['careful', 'prudent', 'defensive', 'hedge', 'protect', 'preserve'],
    'urgency': ['immediately', 'urgent', 'critical', 'emergency', 'drastic', 'severe'],
    'complexity': ['interconnected', 'systemic', 'derivative', 'leverage', 'opaque', 'contagion'],
    'institutional': ['fed', 'central bank', 'treasury', 'regulator', 'policy maker', 'government'],
    'structural': ['fundamental', 'structural', 'secular', 'paradigm', 'regime', 'transformation']
}


class SemanticDriftSimulator:
    def __init__(self, n_docs_per_day=50, random_state=42):
        self.n_docs = n_docs_per_day
        self.rng = np.random.RandomState(random_state)
        self.vectorizer = None
        self.svd = None
        self.baseline_embedding = None

    def _generate_daily_narratives(self, date, market_state):
        vix = market_state.get('vix_close', 20)
        spy_ret = market_state.get('spy_ret_1d', 0)

        if vix > 25 or spy_ret < -0.02:
            regime = 'stress'
            weights = [0.7, 0.2, 0.1]
        elif vix < 15 and spy_ret > 0.005:
            regime = 'calm'
            weights = [0.1, 0.1, 0.8]
        elif spy_ret > 0.01:
            regime = 'recovery'
            weights = [0.1, 0.3, 0.6]
        else:
            regime = 'calm'
            weights = [0.5, 0.3, 0.2]

        docs = []
        for _ in range(self.n_docs):
            chosen_regime = self.rng.choice(['stress', 'recovery', 'calm'], p=weights)
            template = self.rng.choice(NARRATIVE_TEMPLATES[chosen_regime])
            words = template.split()
            if self.rng.random() < 0.3:
                dim = self.rng.choice(list(SEMANTIC_DIMENSIONS.keys()))
                word = self.rng.choice(SEMANTIC_DIMENSIONS[dim])
                idx = self.rng.randint(0, len(words))
                words[idx] = word
            docs.append(' '.join(words))
        return docs

    def fit_baseline(self, narratives):
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english', ngram_range=(1, 2))
        tfidf = self.vectorizer.fit_transform(narratives)
        self.svd = TruncatedSVD(n_components=50, random_state=42)
        self.baseline_embedding = self.svd.fit_transform(tfidf)
        return self

    def compute_drift_metrics(self, daily_narratives, window=21):
        if self.vectorizer is None:
            raise ValueError("Must fit baseline first")

        tfidf = self.vectorizer.transform(daily_narratives)
        current_emb = self.svd.transform(tfidf)

        baseline_centroid = self.baseline_embedding.mean(axis=0)
        current_centroid = current_emb.mean(axis=0)
        drift = 1 - cosine_similarity(
            baseline_centroid.reshape(1, -1),
            current_centroid.reshape(1, -1)
        )[0, 0]

        text = ' '.join(daily_narratives).lower()
        total_words = len(text.split())

        dim_densities = {}
        for dim, words in SEMANTIC_DIMENSIONS.items():
            count = sum(text.count(w) for w in words)
            dim_densities[f'{dim}_density'] = count / total_words

        sim_matrix = cosine_similarity(current_emb)
        mask = np.triu(np.ones_like(sim_matrix, dtype=bool), k=1)
        coherence = sim_matrix[mask].mean()

        all_words = text.split()
        lexical_diversity = len(set(all_words)) / len(all_words) if all_words else 0

        avg_length = np.mean([len(d.split()) for d in daily_narratives])
        unique_bigrams = len(set([' '.join(all_words[i:i+2]) for i in range(len(all_words)-1)]))
        complexity = avg_length * np.log(unique_bigrams + 1)

        return {
            'semantic_drift_score': drift,
            'narrative_coherence': coherence,
            'lexical_diversity': lexical_diversity,
            'complexity_index': complexity,
            **dim_densities
        }


class SemanticFeatureExtractor:
    def __init__(self):
        self.simulator = SemanticDriftSimulator(n_docs_per_day=30)
        self.is_fitted = False

    def extract(self, market_df):
        print("\nExtracting semantic drift features...")
        results = []

        all_narratives = []
        for idx, row in market_df.iterrows():
            state = {
                'vix_close': row.get('vix_close', 20),
                'spy_ret_1d': row.get('spy_ret_1d', 0),
                'date': row['date']
            }
            docs = self.simulator._generate_daily_narratives(row['date'], state)
            all_narratives.extend(docs)

        split_idx = int(len(all_narratives) * 0.3)
        self.simulator.fit_baseline(all_narratives[:split_idx])
        self.is_fitted = True

        window_size = 21
        for i in range(window_size, len(market_df)):
            window_narratives = []
            for j in range(i - window_size, i):
                state = {
                    'vix_close': market_df.iloc[j].get('vix_close', 20),
                    'spy_ret_1d': market_df.iloc[j].get('spy_ret_1d', 0),
                    'date': market_df.iloc[j]['date']
                }
                docs = self.simulator._generate_daily_narratives(market_df.iloc[j]['date'], state)
                window_narratives.extend(docs)

            metrics = self.simulator.compute_drift_metrics(window_narratives)
            metrics['date'] = market_df.iloc[i]['date']
            results.append(metrics)

        semantic_df = pd.DataFrame(results)
        result = market_df.merge(semantic_df, on='date', how='left')

        semantic_cols = [c for c in semantic_df.columns if c != 'date']
        for col in semantic_cols:
            result[col] = result[col].ffill().bfill()

        print(f"Added {len(semantic_cols)} semantic features")
        return result


def add_semantic_features(features_df):
    extractor = SemanticFeatureExtractor()
    return extractor.extract(features_df)
