"""Download files attached to Figshare article 1512427."""
from pathlib import Path
import requests

ARTICLE_ID = "1512427"
API_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)

def main():
    response = requests.get(API_URL, timeout=30)
    response.raise_for_status()
    article = response.json()
    print("Article:", article.get("title", "(title unavailable)"))
    print("Read the article page and confirm its licence/terms before using the data.")
    files = article.get("files", [])
    if not files:
        raise RuntimeError("No attached files were listed by the Figshare API.")
    for item in files:
        name = Path(item["name"]).name
        target = OUT / name
        if target.exists() and target.stat().st_size == item.get("size"):
            print("Already downloaded:", name)
            continue
        print("Downloading:", name)
        with requests.get(item["download_url"], stream=True, timeout=120) as r:
            r.raise_for_status()
            with target.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        print("Saved:", target, target.stat().st_size, "bytes")

if __name__ == "__main__":
    main()
