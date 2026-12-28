"""Download the CDC Diabetes Health Indicators dataset (UCI id 891) to data/diabetes.csv."""
from pathlib import Path

from ucimlrepo import fetch_ucirepo

OUT = Path(__file__).parent / "data" / "diabetes.csv"


def main() -> None:
    ds = fetch_ucirepo(id=891)
    df = ds.data.features.copy()
    df["Diabetes_binary"] = ds.data.targets.iloc[:, 0].values
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"saved {df.shape} -> {OUT}")


if __name__ == "__main__":
    main()
