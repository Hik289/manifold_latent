"""Download the public data sets used in the paper into data/ (or into $HARP_DATA if it is set).

    python scripts/download_data.py                    # everything
    python scripts/download_data.py timeseries textures

timeseries  20 classic series: R datasets, forecast and fpp2 packages (through Rdatasets) and the Mauna Loa CO2
            record of NOAA GML
textures    the USC-SIPI texture volume (Brodatz textures), 64 TIFF images
tabular     seven OpenML tables (pilot study with periodic embeddings, Appendix K)
audio       the free spoken digit data set (pilot study, Appendix K)
"""
from __future__ import annotations

import io
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("HARP_DATA", os.path.join(ROOT, "data"))

RDATASETS = "https://vincentarelbundock.github.io/Rdatasets/csv/{pkg}/{name}.csv"
SERIES = {  # name -> R package
    "AirPassengers": "datasets", "nottem": "datasets", "sunspots": "datasets", "sunspot.year": "datasets",
    "lynx": "datasets", "UKgas": "datasets", "USAccDeaths": "datasets", "ldeaths": "datasets",
    "UKDriverDeaths": "datasets", "JohnsonJohnson": "datasets", "taylor": "forecast", "gas": "forecast",
    "wineind": "forecast", "a10": "fpp2", "h02": "fpp2", "usmelec": "fpp2", "ausbeer": "fpp2",
    "elecequip": "fpp2", "qauselec": "fpp2",
}
CO2 = "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv"
TEXTURES = "https://sipi.usc.edu/database/textures.zip"
FSDD = "https://github.com/Jakobovski/free-spoken-digit-dataset/archive/refs/heads/master.zip"
OPENML = {"bike_sharing": 42712, "house_16H": 574, "elevators": 216, "cpu_act": 197, "adult": 1590,
          "electricity": 151}


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "harp-data-download"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def timeseries():
    out = os.path.join(DATA, "timeseries")
    os.makedirs(out, exist_ok=True)
    for name, pkg in SERIES.items():
        path = os.path.join(out, name + ".csv")
        if not os.path.exists(path):
            open(path, "wb").write(fetch(RDATASETS.format(pkg=pkg, name=name)))
        print("timeseries", name)
    path = os.path.join(out, "co2_mm_mlo.csv")
    if not os.path.exists(path):
        open(path, "wb").write(fetch(CO2))
    print("timeseries co2")


def textures():
    out = os.path.join(DATA, "textures")
    if os.path.isdir(os.path.join(out, "textures")):
        print("textures present")
        return
    os.makedirs(out, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(fetch(TEXTURES))).extractall(out)
    print("textures", len(os.listdir(os.path.join(out, "textures"))), "images")


def tabular():
    import pandas as pd
    from sklearn.datasets import fetch_california_housing, fetch_openml
    out = os.path.join(DATA, "tabular")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "california.csv")
    if not os.path.exists(path):
        d = fetch_california_housing(as_frame=True)
        df = d.frame.rename(columns={"MedHouseVal": "target"})
        df.to_csv(path, index=False)
    for name, did in OPENML.items():
        path = os.path.join(out, name + ".csv")
        if not os.path.exists(path):
            d = fetch_openml(data_id=did, as_frame=True)
            pd.concat([d.data, d.target], axis=1).to_csv(path, index=False)
        print("tabular", name)


def audio():
    out = os.path.join(DATA, "audio")
    if os.path.isdir(os.path.join(out, "free-spoken-digit-dataset-master")):
        print("audio present")
        return
    os.makedirs(out, exist_ok=True)
    zipfile.ZipFile(io.BytesIO(fetch(FSDD))).extractall(out)
    print("audio done")


if __name__ == "__main__":
    jobs = {"timeseries": timeseries, "textures": textures, "tabular": tabular, "audio": audio}
    for name in (sys.argv[1:] or list(jobs)):
        jobs[name]()
