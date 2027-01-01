"""Ready-made example localities: public data that OpenAVMKit downloads by itself, without an account.

Each example has a folder in ``resources/examples``, which comes with OpenAVMKit:

- ``settings.json``: the locality's settings
- ``manifest.json``: where its data files are, with the size and checksum of each, and where they came from

The data files are in public storage. A published file is never changed: new data gets a new version, in a new folder.
So a given release of OpenAVMKit always uses the data it was tested with.
"""

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from openavmkit.utilities.text import read_text

_EXAMPLES = Path(__file__).parent / "resources" / "examples"
# What get_example put in the folder, so that it can tell a file you changed from one that is only out of date.
_RECORD = ".openavmkit-example.json"
_TRIES = 4


def list_examples() -> list[str]:
    """The localities that `get_example` can download.

    Returns
    -------
    list[str]
        Their slugs, such as "us-nc-guilford"
    """
    return sorted(p.parent.name for p in _EXAMPLES.glob("*/manifest.json"))


def get_example(locality: str, folder: str = "in", verbose: bool = False) -> list[str]:
    """Put an example locality's settings and data in a folder.

    Files that are already there and right are not downloaded again. A file you changed is never replaced: delete it to
    get the original back.

    Parameters
    ----------
    locality : str
        The example's slug: one of `list_examples`
    folder : str, optional
        Where to put the files. Default is "in", the input folder of the current locality.
    verbose : bool, optional
        Whether to print each file. Default is False.

    Returns
    -------
    list[str]
        Files that differ from the example's and were kept, because you changed them
    """
    if locality not in list_examples():
        raise ValueError(f"'{locality}' isn't an example. The examples are: {', '.join(list_examples())}")
    manifest = json.loads(read_text(_EXAMPLES / locality / "manifest.json"))
    settings = (_EXAMPLES / locality / "settings.json").read_bytes()
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    placed = _read_record(root / _RECORD)
    record = dict(placed)

    wanted = {"settings.json": hashlib.sha256(settings).hexdigest()} | {n: f["sha256"] for n, f in manifest["files"].items()}
    missing, kept = [], []
    for name, sha in wanted.items():
        path = root / name
        have = _sha256(path) if path.exists() else None
        if have == sha:
            record[name] = sha
        elif have is None or have == placed.get(name):
            missing.append(name)
        else:
            kept.append(name)

    size = sum(manifest["files"][n]["bytes"] for n in missing if n in manifest["files"])
    if missing:
        print(f"Getting the {locality} example, version {manifest['version']}: {len(missing)} files, {size / 1e6:,.0f} MB...")

    def fetch(name: str) -> str:
        if name == "settings.json":
            _replace(root / name, settings)
        else:
            _download(f"{manifest['url']}/{name}", root / name, manifest["files"][name])
        if verbose:
            print(f"--> {name}")
        return name

    try:
        with ThreadPoolExecutor(4) as pool:
            for name in pool.map(fetch, missing):
                record[name] = wanted[name]
    finally:
        _replace(root / _RECORD, json.dumps(record, indent=1).encode("utf-8"))

    if kept:
        print(f"Kept your own version of: {', '.join(kept)}. Delete a file and run this again to get the example's.")
    print(f"The {locality} example is ready. {manifest['credit']}")
    return kept


#######################################
# PRIVATE
#######################################


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _read_record(path: Path) -> dict:
    try:
        return json.loads(read_text(path))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _replace(path: Path, contents: bytes):
    """Write a file whole or not at all."""
    part = path.with_name(path.name + ".part")
    part.write_bytes(contents)
    os.replace(part, path)


def _download(url: str, path: Path, expected: dict):
    """Download to a temporary name, check it, and only then put it in place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        for attempt in range(1, _TRIES + 1):
            try:
                sha = hashlib.sha256()
                with requests.get(url, stream=True, timeout=60) as r, open(part, "wb") as f:
                    r.raise_for_status()
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        sha.update(chunk)
                if sha.hexdigest() != expected["sha256"]:
                    raise OSError("the contents don't match the example's checksum")
                break
            except OSError as e:  # requests' own errors are OSErrors too
                status = getattr(getattr(e, "response", None), "status_code", None)
                if attempt == _TRIES or (status is not None and 400 <= status < 500 and status not in (408, 429)):
                    raise OSError(f"Couldn't download {url}: {e}") from e
                time.sleep(2**attempt)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
