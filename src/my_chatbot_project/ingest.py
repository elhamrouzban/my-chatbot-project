"""Step 1: extract text from the PDFs in data/.

Run it with:  uv run ingest

For every PDF in data/: read the text of all pages and print a short summary.
"""


from pypdf import PdfReader
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


def main() -> None:
    print("Reading PDFs from:", DATA_DIR)

    for pdf_path in sorted(DATA_DIR.glob("*.pdf")):
        reader = PdfReader(pdf_path)

        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"

        print()
        print("File:", pdf_path.name)
        print("Number of pages:", len(reader.pages))
        print("Number of characters:", len(text))
        print("Start of the text:")
        print(text[:500])


if __name__ == "__main__":
    main()
