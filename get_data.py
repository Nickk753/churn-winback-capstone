# Downloads the UCI "Online Retail II" dataset into data/raw/
# Run: python get_data.py
#
# If the download does not work, download the zip by hand from
# https://archive.ics.uci.edu/dataset/502/online+retail+ii
# and put online_retail_II.xlsx in the data/raw/ folder.

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
FOLDER = Path(__file__).parent / "data" / "raw"
FILE = FOLDER / "online_retail_II.xlsx"

# fingerprint of the exact file we used, so we know everyone has the same data
EXPECTED_SHA256 = "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if FILE.exists() and sha256(FILE) == EXPECTED_SHA256:
    print("Data is already there:", FILE)
else:
    FOLDER.mkdir(parents=True, exist_ok=True)
    print("Downloading", URL)
    zipped = urllib.request.urlopen(URL, timeout=120).read()
    zipfile.ZipFile(io.BytesIO(zipped)).extractall(FOLDER)
    if sha256(FILE) != EXPECTED_SHA256:
        raise SystemExit("The downloaded file is different from the one we used.")
    print("Saved", FILE)
