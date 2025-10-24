import pandas as pd
from sklearn.metrics import classification_report

def evaluate(pred_labels, y_true):
    """
    Evaluate DBSCAN results.
    - pred_labels: array-like from DBSCAN (noise = -1)
    - y_true: series of 'normal'/'anomaly' or numeric mapped to 0/1
    Returns pandas DataFrame with classification report.
    """
    if y_true is None:
        print("⚠️ No ground truth labels available for evaluation.")
        return pd.DataFrame()

    # Convert predictions to 'normal' / 'anomaly'
    y_pred = ["anomaly" if lbl == -1 else "normal" for lbl in pred_labels]

    # Normalize ground truth to 'normal'/'anomaly' strings only
    def to_binary(v):
        try:
            if isinstance(v, str):
                return "normal" if v.strip().lower() == "normal" else "anomaly"
            else:
                return "normal" if int(v) == 0 else "anomaly"
        except:
            return "anomaly"

    y_true_bin = [to_binary(v) for v in y_true]

    # Now both y_true_bin and y_pred are strings only
    report = classification_report(
        y_true_bin, y_pred, labels=["normal", "anomaly"], output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report).transpose()
    print(report_df)
    return report_df
