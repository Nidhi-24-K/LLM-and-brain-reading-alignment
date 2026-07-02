from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

SOURCE_FILES = {
    "fig2": (
        "https://static-content.springer.com/esm/"
        "art%3A10.1038%2Fs43588-025-00863-0/"
        "MediaObjects/43588_2025_863_MOESM7_ESM.zip"
    ),
    "fig3": (
        "https://static-content.springer.com/esm/"
        "art%3A10.1038%2Fs43588-025-00863-0/"
        "MediaObjects/43588_2025_863_MOESM8_ESM.zip"
    ),
    "fig4": (
        "https://static-content.springer.com/esm/"
        "art%3A10.1038%2Fs43588-025-00863-0/"
        "MediaObjects/43588_2025_863_MOESM9_ESM.zip"
    ),
}


def download_file(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as response:
        output_path.write_bytes(response.read())


def extract_zip(zip_path: Path, output_dir: Path) -> None:
    with ZipFile(zip_path) as archive:
        archive.extractall(output_dir)


def main() -> None:
    for figure_name, url in SOURCE_FILES.items():
        zip_path = RAW_DATA_DIR / f"source_data_{figure_name}.zip"
        print(f"Downloading Source Data {figure_name.upper()}...")
        download_file(url, zip_path)
        print(f"Saved ZIP to {zip_path}")

        print("Extracting source data...")
        extract_zip(zip_path, RAW_DATA_DIR)
        print(f"Extracted files into {RAW_DATA_DIR}\n")


if __name__ == "__main__":
    main()
