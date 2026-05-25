"""
topological_analysis.py
Persistent homology, network graphs, and manifold learning for regime detection.
"""

import numpy as np
import pandas as pd
from sklearn.manifold import Isomap
from sklearn.neighbors import kneighbors_graph
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import pdist, squareform
import warnings
warnings.filterwarnings('ignore')


class MarketManifold:
    """
    Maps market states into a low-dimensional manifold using Isomap.
    Detects when the market trajectory enters dangerous regions of the manifold.
    """

    def __init__(self, n_neighbors=10, n_components=3):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.isomap = None
        self.embedding = None
        self.knn_graph = None

    def fit(self, X):
        """Fit Isomap and return embedding."""
        self.isomap = Isomap(
            n_neighbors=self.n_neighbors,
            n_components=self.n_components,
            path_method='auto'
        )
        self.embedding = self.isomap.fit_transform(X)
        self.knn_graph = kneighbors_graph(X, n_neighbors=self.n_neighbors, mode='distance')
        return self.embedding

    def compute_geodesic_distances(self):
        """Compute geodesic distances on the manifold."""
        if self.knn_graph is None:
            raise ValueError("Must fit first")
        dist_matrix = shortest_path(self.knn_graph, directed=False, method='D')
        return dist_matrix

    def detect_boundary_crossing(self, window=21):
        """
        Detect when the current state is near the boundary of the learned manifold.
        Boundary states often precede regime changes.
        """
        if self.embedding is None:
            raise ValueError("Must fit first")

        n = len(self.embedding)
        boundary_scores = np.zeros(n)

        for i in range(window, n):
            local_points = self.embedding[max(0, i-window):i]
            current = self.embedding[i]
            dists = np.linalg.norm(local_points - current, axis=1)
            boundary_scores[i] = dists.max()

        boundary_scores = (boundary_scores - boundary_scores.mean()) / (boundary_scores.std() + 1e-8)
        return boundary_scores

    def compute_persistence(self, window=63):
        """
        Approximate topological persistence using connected components.
        Measures how stable the market topology is over time.
        """
        n = len(self.embedding)
        persistence = []

        for i in range(window, n):
            local_emb = self.embedding[i-window:i]
            dists = squareform(pdist(local_emb))

            thresholds = np.linspace(dists.min(), dists.max(), 20)
            n_components = []

            for t in thresholds:
                adj = (dists <= t).astype(int)
                np.fill_diagonal(adj, 0)
                visited = np.zeros(len(adj), dtype=bool)
                comp_count = 0
                for j in range(len(adj)):
                    if not visited[j]:
                        comp_count += 1
                        stack = [j]
                        while stack:
                            node = stack.pop()
                            if not visited[node]:
                                visited[node] = True
                                neighbors = np.where(adj[node])[0]
                                stack.extend(neighbors)
                n_components.append(comp_count)

            persistence.append({
                'date_idx': i,
                'birth_death_ratio': np.std(n_components) / (np.mean(n_components) + 1e-8),
                'max_components': max(n_components),
                'min_components': min(n_components)
            })

        return pd.DataFrame(persistence)


class CrossAssetNetwork:
    """
    Builds dynamic correlation networks and computes network topology metrics.
    """

    def __init__(self, assets=None):
        self.assets = assets or ['spy', 'tlt', 'gld', 'dxy', 'copper', 'oil']

    def build_correlation_network(self, returns_df, window=21, threshold=0.3):
        """
        Build rolling correlation network and extract topological features.
        """
        n = len(returns_df)
        network_features = []

        for i in range(window, n):
            local_rets = returns_df.iloc[i-window:i]
            corr = local_rets.corr().values

            adj = (np.abs(corr) > threshold).astype(float)
            np.fill_diagonal(adj, 0)

            degrees = adj.sum(axis=1)

            clustering = []
            for j in range(len(adj)):
                neighbors = np.where(adj[j] > 0)[0]
                if len(neighbors) < 2:
                    clustering.append(0)
                else:
                    sub = adj[np.ix_(neighbors, neighbors)]
                    possible = len(neighbors) * (len(neighbors) - 1)
                    actual = sub.sum() / 2
                    clustering.append(actual / (possible / 2) if possible > 0 else 0)

            n_nodes = len(adj)
            density = adj.sum() / (n_nodes * (n_nodes - 1))

            visited = np.zeros(n_nodes, dtype=bool)
            n_comp = 0
            for j in range(n_nodes):
                if not visited[j]:
                    n_comp += 1
                    stack = [j]
                    while stack:
                        node = stack.pop()
                        if not visited[node]:
                            visited[node] = True
                            stack.extend(np.where(adj[node] > 0)[0])

            network_features.append({
                'date_idx': i,
                'network_density': density,
                'avg_clustering': np.mean(clustering),
                'max_degree': degrees.max(),
                'min_degree': degrees.min(),
                'degree_std': degrees.std(),
                'n_components': n_comp,
                'avg_degree': degrees.mean(),
                'eigenvalue_dispersion': np.std(np.linalg.eigvalsh(corr))
            })

        return pd.DataFrame(network_features)

    def compute_information_flow(self, returns_df, window=21):
        """
        Compute directed information flow using Granger causality approximation.
        """
        from sklearn.linear_model import Ridge

        n = len(returns_df)
        flow_features = []
        assets = self.assets

        for i in range(window + 5, n):
            local = returns_df.iloc[i-window:i]

            driver_scores = {}

            for target in assets:
                target_rets = local[f'{target}_close_ret_1d'].values[1:]

                predictors = []
                for src in assets:
                    pred = local[f'{src}_close_ret_1d'].values[:-1]
                    predictors.append(pred)

                X = np.column_stack(predictors)
                y = target_rets

                model_full = Ridge(alpha=1.0).fit(X, y)
                r2_full = model_full.score(X, y)

                importance = {}
                for idx, src in enumerate(assets):
                    X_reduced = np.delete(X, idx, axis=1)
                    model_red = Ridge(alpha=1.0).fit(X_reduced, y)
                    r2_red = model_red.score(X_reduced, y)
                    importance[src] = max(0, r2_full - r2_red)

                driver_scores[target] = importance

            total_influence = {a: 0 for a in assets}
            for target, influences in driver_scores.items():
                for src, inf in influences.items():
                    total_influence[src] += inf

            max_driver = max(total_influence, key=total_influence.get)
            max_influence = total_influence[max_driver]

            flow_features.append({
                'date_idx': i,
                'max_driver': max_driver,
                'max_influence': max_influence,
                'influence_entropy': -sum(
                    v / sum(total_influence.values()) * np.log(v / sum(total_influence.values()) + 1e-8)
                    for v in total_influence.values()
                ) if sum(total_influence.values()) > 0 else 0,
                'driver_concentration': max_influence / (sum(total_influence.values()) + 1e-8)
            })

        return pd.DataFrame(flow_features)


def extract_topological_features(features_df):
    """
    Main entry point: extract all topological and network features.
    """
    print("\nExtracting topological features...")

    feature_cols = [c for c in features_df.columns 
                    if c not in ['date', 'target_vol_spike', 'target_regime_shift', 
                                'target_drawdown', 'max_driver']]

    X = features_df[feature_cols].values

    # 1. Manifold embedding
    manifold = MarketManifold(n_neighbors=15, n_components=3)
    embedding = manifold.fit(X)

    # 2. Boundary detection
    boundary_scores = manifold.detect_boundary_crossing(window=21)

    # 3. Persistence
    persistence = manifold.compute_persistence(window=63)

    # 4. Network analysis
    ret_cols = [c for c in features_df.columns if '_ret_1d' in c]
    returns_df = features_df[ret_cols].copy()

    network = CrossAssetNetwork()
    network_feats = network.build_correlation_network(returns_df, window=21, threshold=0.3)

    # 5. Information flow
    flow_feats = network.compute_information_flow(returns_df, window=21)

    # Merge all
    result = features_df.copy()

    result['manifold_x'] = embedding[:, 0]
    result['manifold_y'] = embedding[:, 1]
    result['manifold_z'] = embedding[:, 2]
    result['boundary_score'] = boundary_scores

    for col in ['birth_death_ratio', 'max_components', 'min_components']:
        result[col] = np.nan
        result.loc[persistence['date_idx'].values, col] = persistence[col].values

    for col in ['network_density', 'avg_clustering', 'max_degree', 'degree_std',
                'n_components', 'eigenvalue_dispersion']:
        result[col] = np.nan
        result.loc[network_feats['date_idx'].values, col] = network_feats[col].values

    for col in ['max_influence', 'influence_entropy', 'driver_concentration']:
        result[col] = np.nan
        result.loc[flow_feats['date_idx'].values, col] = flow_feats[col].values

    # Forward fill NaNs
    topo_cols = ['manifold_x', 'manifold_y', 'manifold_z', 'boundary_score',
                 'birth_death_ratio', 'max_components', 'min_components',
                 'network_density', 'avg_clustering', 'max_degree', 'degree_std',
                 'n_components', 'eigenvalue_dispersion',
                 'max_influence', 'influence_entropy', 'driver_concentration']

    for col in topo_cols:
        if col in result.columns:
            result[col] = result[col].ffill().bfill()

    print(f"Added {len(topo_cols)} topological features")
    return result
