"""Fetch Kepler KOI labels from the NASA Exoplanet Archive."""
import io
import pandas as pd
import requests

URL = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query="
       "select+kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration,koi_depth"
       "+from+cumulative&format=csv")


def load_labels(path="data/koi_labels.csv"):
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        r = requests.get(URL, timeout=60)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df = df[df.koi_disposition.isin(["CONFIRMED", "FALSE POSITIVE"])].dropna(
            subset=["koi_period", "koi_time0bk", "koi_duration"])
        df["label"] = (df.koi_disposition == "CONFIRMED").astype(int)
        df.to_csv(path, index=False)
        return df


if __name__ == "__main__":
    d = load_labels()
    print(len(d), d.label.value_counts().to_dict(), d.kepid.nunique(), "stars")
