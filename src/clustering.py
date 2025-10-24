from sklearn.cluster import DBSCAN

def run_dbscan(X, eps=0.5, min_samples=5):
    """Apply DBSCAN clustering"""
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = db.fit_predict(X)
    return labels
