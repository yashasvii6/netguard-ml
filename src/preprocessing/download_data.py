import shutil
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

RAW_DIR = Path("data/raw")
TMP_DIR = RAW_DIR / "_unzipped"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading MachineLearningCSV.zip (this can take a few minutes)...")
    zip_path = hf_hub_download(
        repo_id="bencorn/CICIDS2017",
        filename="csvs/MachineLearningCSV.zip",
        repo_type="dataset",
    )
    print("Downloaded to:", zip_path)

    with zipfile.ZipFile(zip_path) as z:
        z.extractall(TMP_DIR)

    for csv_file in TMP_DIR.rglob("*.csv"):
        shutil.move(str(csv_file), RAW_DIR / csv_file.name)
    shutil.rmtree(TMP_DIR)

    print("\nFiles now in data/raw:")
    for f in sorted(RAW_DIR.glob("*.csv")):
        print(f"  {f.name}  ({f.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
