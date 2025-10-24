import argparse
from src.data_loader import load_data
from src.preprocess import preprocess
from src.clustering import run_dbscan
from src.evaluator import evaluate

def main(data_path, eps, min_samples):
    print(f"📂 Loading dataset from {data_path}...")
    df = load_data(data_path)

    print("⚙️ Preprocessing dataset...")
    X, y, df_processed = preprocess(df)

    print("🚀 Running DBSCAN...")
    labels = run_dbscan(X, eps=eps, min_samples=min_samples)
    df_processed['cluster'] = labels

    print("📊 Evaluating results...")
    report = evaluate(labels, y)
    print(report)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DBSCAN Intrusion Detection")
    parser.add_argument("--data", type=str, default="data/Train_data.csv", help="Path to dataset CSV")
    parser.add_argument("--eps", type=float, default=0.5, help="DBSCAN eps parameter")
    parser.add_argument("--min_samples", type=int, default=5, help="DBSCAN min_samples parameter")
    args = parser.parse_args()

    main(args.data, args.eps, args.min_samples)
