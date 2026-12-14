"""Compatibility entry point for manifest-based holdout evaluation."""
from battery_prediction.models.training import evaluate as evaluate_holdout

def evaluate(data_path="data/telemetry.csv", models_dir="models", seed=42):
    # The recorded training split, not a new random split, determines holdout rows.
    return evaluate_holdout(data_path, models_dir).to_dict(orient="records")

def cli_main(args):
    for row in evaluate(args.data, args.models):
        print(row)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/telemetry.csv")
    p.add_argument("--models", default="models")
    cli_main(p.parse_args())
