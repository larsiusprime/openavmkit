"""Example localities: what ships with OpenAVMKit, and downloading the data without losing anyone's changes."""

import hashlib
import json
import re

import pytest
import requests

from openavmkit import examples
from openavmkit.data import _STREETS_VERSION
from openavmkit.utilities.settings import load_settings

SLUGS = examples.list_examples()
FILES = {"parcels.csv": b"key\n1\n", "geo/parcels.parquet": b"shapes"}


def _sha(b):
    return hashlib.sha256(b).hexdigest()


class _Response:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}", response=self)

    def iter_content(self, _):
        if isinstance(self.body, Exception):
            yield b"half"
            raise self.body
        yield self.body


@pytest.fixture
def example(tmp_path, monkeypatch):
    """An example called us-zz-test, in storage that is a dict. Returns the folder to fill, the storage, and a publisher."""
    shipped = tmp_path / "shipped"
    store, asked = {}, []

    def publish(version, files, settings=b"{}\n"):
        url = f"https://example.test/us-zz-test/{version}"
        store.update({f"{url}/{n}": [b] for n, b in files.items()})
        (shipped / "us-zz-test").mkdir(parents=True, exist_ok=True)
        (shipped / "us-zz-test/settings.json").write_bytes(settings)
        (shipped / "us-zz-test/manifest.json").write_text(json.dumps({
            "version": version, "url": url, "credit": "Credit.",
            "files": {n: {"bytes": len(b), "sha256": _sha(b)} for n, b in files.items()}}))

    def get(url, **_):
        asked.append(url)
        bodies = store.get(url)
        if bodies is None:
            return _Response(b"", 404)
        return _Response(bodies.pop(0) if len(bodies) > 1 else bodies[0])

    monkeypatch.setattr(examples, "_EXAMPLES", shipped)
    monkeypatch.setattr(examples.requests, "get", get)
    monkeypatch.setattr(examples.time, "sleep", lambda _: None)
    publish("2027-01", FILES)
    return tmp_path / "in", store, asked, publish


def _run(folder):
    return examples.get_example("us-zz-test", str(folder))


def test_it_gets_everything_once(example):
    folder, _, asked, _ = example
    assert _run(folder) == []
    assert {n: (folder / n).read_bytes() for n in FILES} == FILES and (folder / "settings.json").read_bytes() == b"{}\n"
    assert len(asked) == len(FILES)
    _run(folder)
    assert len(asked) == len(FILES)  # nothing is downloaded again


def test_your_changes_are_kept(example, capsys):
    folder, _, _, publish = example
    _run(folder)
    (folder / "settings.json").write_text('{"mine": 1}')
    (folder / "parcels.csv").write_text("mine")
    (folder / "notes.txt").write_text("mine too")
    publish("2027-06", {"parcels.csv": b"new", "geo/parcels.parquet": b"new shapes"}, b'{"new": 1}\n')
    assert sorted(_run(folder)) == ["parcels.csv", "settings.json"]
    assert (folder / "settings.json").read_text() == '{"mine": 1}' and (folder / "parcels.csv").read_text() == "mine"
    assert (folder / "notes.txt").read_text() == "mine too"
    assert (folder / "geo/parcels.parquet").read_bytes() == b"new shapes"  # not changed by you, so it's brought up to date
    assert "Kept your own version of" in capsys.readouterr().out
    (folder / "parcels.csv").unlink()
    _run(folder)
    assert (folder / "parcels.csv").read_bytes() == b"new"


def test_a_file_from_before_get_example_is_kept(example):
    folder, *_ = example
    folder.mkdir()
    (folder / "parcels.csv").write_text("from somewhere else")
    assert _run(folder) == ["parcels.csv"]
    assert (folder / "parcels.csv").read_text() == "from somewhere else"


@pytest.mark.parametrize("bad", [requests.ConnectionError("dropped"), b"garbled"])
def test_a_bad_download_is_tried_again(example, bad):
    folder, store, _, _ = example
    url = next(u for u in store if u.endswith("parcels.csv"))
    store[url] = [bad, FILES["parcels.csv"]]
    _run(folder)
    assert (folder / "parcels.csv").read_bytes() == FILES["parcels.csv"]


def test_a_download_that_keeps_failing_leaves_nothing_behind_and_can_be_resumed(example):
    folder, store, asked, _ = example
    url = next(u for u in store if u.endswith(".parquet"))
    store[url] = [requests.ConnectionError("dropped")]
    with pytest.raises(OSError, match="Couldn't download"):
        _run(folder)
    assert not (folder / "geo/parcels.parquet").exists() and not list(folder.rglob("*.part"))
    store[url] = [FILES["geo/parcels.parquet"]]
    asked.clear()
    _run(folder)
    assert (folder / "geo/parcels.parquet").read_bytes() == FILES["geo/parcels.parquet"]
    assert not any(u.endswith("parcels.csv") for u in asked)  # the one that worked isn't downloaded again


def test_a_missing_file_fails_at_once(example):
    folder, store, asked, _ = example
    url = next(u for u in store if u.endswith("parcels.csv"))
    del store[url]
    with pytest.raises(OSError, match="404"):
        _run(folder)
    assert asked.count(url) == 1


def test_an_unknown_locality_says_which_there_are():
    with pytest.raises(ValueError, match="us-nc-guilford"):
        examples.get_example("us-zz-nowhere")


def test_the_examples_that_ship():
    assert SLUGS == ["us-nc-guilford", "us-va-petersburgcity"]


@pytest.mark.parametrize("slug", SLUGS)
def test_settings_only_name_files_that_are_published(slug):
    folder = examples._EXAMPLES / slug
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    settings = load_settings(str(folder / "settings.json"))
    assert settings["locality"]["slug"] == slug
    named = {e["filename"] for e in settings["data"]["load"].values() if isinstance(e, dict) and "filename" in e}
    assert named and named <= set(manifest["files"])  # the case counts: storage and Linux tell parcels.csv from Parcels.csv
    assert manifest["url"].endswith(f"/{slug}/{manifest['version']}")
    for name, f in manifest["files"].items():
        assert not name.startswith("/") and ".." not in name and "\\" not in name
        assert f["bytes"] > 0 and re.fullmatch(r"[0-9a-f]{64}", f["sha256"])


@pytest.mark.parametrize("slug", SLUGS)
def test_street_files_are_from_the_current_calculation(slug):
    """If this fails, `_STREETS_VERSION` was raised: rebuild the examples' streets and publish a new version of the data
    ("Example localities" in AGENTS.md). Otherwise everyone who runs an example first has to rebuild its streets."""
    manifest = json.loads((examples._EXAMPLES / slug / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["streets_version"] == _STREETS_VERSION
