"""Standalone command-line script; import has no execution side effects."""

if __name__ == "__main__":
    import datetime
    import hashlib
    import json
    import zipfile
    from pathlib import Path

    import requests

    root = Path(__file__).resolve().parents[1]
    for name in [
        "data/raw",
        "data/processed",
        "data/database",
        "data/indexes",
        "scripts",
        "tests",
        "evaluation",
        "outputs",
        "logs",
        "docs",
        "configs",
        "app",
    ]:
        (root / name).mkdir(parents=True, exist_ok=True)
    url = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"
    archive = root / "data/raw/olist_brazilian_ecommerce.zip"
    if not archive.exists():
        with requests.get(url, stream=True, timeout=(30, 180)) as response:
            response.raise_for_status()
            with archive.open("wb") as handle:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        handle.write(chunk)
    if not zipfile.is_zipfile(archive):
        raise RuntimeError("Download is not a ZIP archive; login or manual download may be required.")
    with zipfile.ZipFile(archive) as z:
        if z.testzip():
            raise RuntimeError("ZIP integrity check failed")
        for item in z.infolist():
            target = (root / "data/raw" / item.filename).resolve()
            if not target.is_relative_to((root / "data/raw").resolve()):
                raise RuntimeError("Unsafe archive path")
        z.extractall(root / "data/raw")
        members = [{"name": x.filename, "bytes": x.file_size} for x in z.infolist()]
    manifest = {
        "dataset": "Brazilian E-Commerce Public Dataset by Olist",
        "publisher": "Olist",
        "source": "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
        "download_url": url,
        "downloaded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "archive_bytes": archive.stat().st_size,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "license": "CC BY-NC-SA 4.0 (per publisher data card; retain attribution and verify terms before redistribution/commercial use)",
        "files": members,
    }
    (root / "docs/data_source_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
