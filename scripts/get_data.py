"""Download UCI Online Retail II (CC BY 4.0) into data/raw/.

Usage: python scripts/get_data.py
If your network blocks the download, download the zip manually from
https://archive.ics.uci.edu/dataset/502/online+retail+ii and unzip
online_retail_II.xlsx into data/raw/.
"""
import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
DEST = Path(__file__).resolve().parents[1] / "data" / "raw"
EXPECTED_SHA256 = "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"

def main():
    DEST.mkdir(parents=True, exist_ok=True)
    xlsx = DEST / "online_retail_II.xlsx"
    if xlsx.exists() and hashlib.sha256(xlsx.read_bytes()).hexdigest() == EXPECTED_SHA256:
        print("Data already present and checksum matches:", xlsx)
        return
    print("Downloading", URL)
    blob = urllib.request.urlopen(URL, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        z.extractall(DEST)
    xlsx = DEST / "online_retail_II.xlsx"
    digest = hashlib.sha256(xlsx.read_bytes()).hexdigest()
    print("Saved", xlsx, "sha256", digest)
    if EXPECTED_SHA256 and digest != EXPECTED_SHA256:
        raise SystemExit("Checksum mismatch: the file differs from the one used in the report.")

if __name__ == "__main__":
    main()
