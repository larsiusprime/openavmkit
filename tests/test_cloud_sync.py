"""Where a locality's data comes from, and cloud sync, against a cloud that is a dictionary. Dates are set by hand, so no test waits."""
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from openavmkit import examples, pipeline
from openavmkit.cloud import cloud as clouds
from openavmkit.cloud.base import SYNC_BACKUPS, SYNC_RECORD, CloudFile, CloudService, SyncConflict

NOW = datetime.now(timezone.utc)
SETTINGS = "us/nc/place/settings.json"


class FakeCloud(CloudService):
    def __init__(self, access="read_write", name="ours"):
        super().__init__("azure", None, access)
        self.name = name
        self.files = {}  # name: (content, when)
        self.cut_off = None  # None, "error" or "short"
        self.uploads = []

    def put(self, name, content, days):
        self.files[name] = (content, NOW + timedelta(days=days))

    def place(self):
        return self.name

    def list_files(self, remote_path):
        return [CloudFile(n, when, len(c)) for n, (c, when) in self.files.items() if n.startswith(remote_path)]

    def download_file(self, remote_file, local_file_path):
        super().download_file(remote_file, local_file_path)
        content = self.files[remote_file.name][0]
        with open(local_file_path, "wb") as f:
            f.write(content[: len(content) // 2] if self.cut_off else content)
        if self.cut_off == "error":
            raise ConnectionError("dropped")

    def upload_file(self, remote_file_path, local_file_path):
        super().upload_file(remote_file_path, local_file_path)
        self.uploads.append(remote_file_path)
        self.files[remote_file_path] = (Path(local_file_path).read_bytes(), datetime.now(timezone.utc))

    def sync(self, **kwargs):
        self.sync_files("us-nc-place", "in", "us/nc/place/", ignore_paths=["cloud.json"], **kwargs)


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "in").mkdir()
    return tmp_path / "in" / "settings.json"


def write(path, content, days=0):
    path.write_bytes(content)
    when = (NOW + timedelta(days=days)).timestamp()
    os.utime(path, (when, when))


@pytest.mark.parametrize("access", ["read_only", "read_write"])
def test_a_file_changed_on_both_sides_stops_it_before_anything_is_copied(local, access):
    cloud = FakeCloud(access)
    cloud.put(SETTINGS, b"original", days=-9)
    cloud.sync()
    write(local, b"my edits", days=1)
    write(local.parent / "mine.csv", b"new here")
    cloud.put(SETTINGS, b"theirs, newer", days=2)
    cloud.put("us/nc/place/theirs.csv", b"new there", days=2)
    with pytest.raises(SyncConflict, match="keep_mine.*settings.json") as e:
        cloud.sync()
    assert e.value.files == ["settings.json"]
    assert local.read_bytes() == b"my edits" and cloud.files[SETTINGS][0] == b"theirs, newer"
    assert cloud.uploads == [] and not (local.parent / "theirs.csv").exists()

    cloud.sync(keep_cloud=["settings.json"])
    assert local.read_bytes() == b"theirs, newer" and backups(local) == [b"my edits"]
    assert (local.parent / "theirs.csv").exists() and cloud.uploads == (["us/nc/place/mine.csv"] if access == "read_write" else [])


@pytest.mark.parametrize("keep", [True, ["settings.json"], ["in/settings.json"]])
def test_keep_mine_replaces_the_clouds(local, keep):
    cloud = FakeCloud()
    cloud.put(SETTINGS, b"original", days=-9)
    cloud.sync()
    cloud.put(SETTINGS, b"theirs", days=1)
    write(local, b"my edits, newer", days=2)
    with pytest.raises(SyncConflict):
        cloud.sync()
    with pytest.raises(SyncConflict):
        cloud.sync(keep_mine=["other.json"])
    cloud.sync(keep_mine=keep)
    assert cloud.files[SETTINGS][0] == b"my edits, newer"
    cloud.sync()
    assert cloud.uploads == [SETTINGS]  # settled


def test_keep_mine_without_write_access_keeps_it_until_the_cloud_changes_again(local):
    cloud = FakeCloud("read_only")
    write(local, b"mine")
    cloud.put(SETTINGS, b"theirs", days=-5)
    cloud.sync(keep_mine=True)
    cloud.sync()
    assert local.read_bytes() == b"mine" and cloud.files[SETTINGS][0] == b"theirs"
    cloud.put(SETTINGS, b"theirs again", days=1)
    with pytest.raises(SyncConflict):
        cloud.sync()


def test_one_choice_for_some_files_and_another_for_the_rest(local):
    cloud = FakeCloud()
    other = local.parent / "parcels.csv"
    for path in (local, other):
        write(path, b"mine")
        cloud.put(f"us/nc/place/{path.name}", b"theirs", days=-5)
    with pytest.raises(ValueError, match="both"):
        cloud.sync(keep_mine=True, keep_cloud=True)
    with pytest.raises(ValueError, match="both"):
        cloud.sync(keep_mine=["parcels.csv"], keep_cloud=["parcels.csv"])
    cloud.sync(keep_mine=["settings.json"], keep_cloud=True)
    assert cloud.files[SETTINGS][0] == b"mine" and other.read_bytes() == b"theirs"


def test_the_same_change_on_both_sides_is_no_conflict(local):
    cloud = FakeCloud()
    cloud.put(SETTINGS, b"original", days=-9)
    cloud.sync()
    write(local, b"agreed", days=1)
    cloud.put(SETTINGS, b"agreed", days=2)
    cloud.sync()
    assert cloud.uploads == []


def test_a_change_on_one_side_is_copied_whatever_the_dates_say(local):
    cloud = FakeCloud()
    cloud.put(SETTINGS, b"original", days=-9)
    cloud.sync()
    write(local, b"0riginal", days=-20)  # same size, older date
    cloud.sync()
    assert cloud.files[SETTINGS][0] == b"0riginal"
    cloud.put(SETTINGS, b"theirs", days=-15)
    cloud.sync()
    assert local.read_bytes() == b"theirs"
    cloud.sync()
    os.utime(local)  # touched, not changed
    cloud.sync()
    assert cloud.uploads == [SETTINGS]


@pytest.mark.parametrize("mine, days", [(b"mine", -5), (b"mine", 5), (b"theirz", 0)])  # older, newer, and alike
def test_without_a_record_dates_decide_nothing(local, mine, days):
    """The two were never synced, so neither is known to be the newer version of the other."""
    cloud = FakeCloud()
    write(local, mine, days=days)
    cloud.put(SETTINGS, b"theirs", days=0)
    with pytest.raises(SyncConflict):
        cloud.sync()
    assert local.read_bytes() == mine and cloud.files[SETTINGS][0] == b"theirs"


def test_the_same_file_needs_no_record_to_be_in_sync(local):
    """As in a folder synced by 0.8, where the dates can be far apart."""
    cloud = FakeCloud()
    write(local, b"original", days=-3)
    cloud.put(SETTINGS, b"original", days=-90)
    cloud.sync()
    assert cloud.uploads == []
    write(local, b"my edits", days=-2)
    cloud.sync()
    assert cloud.files[SETTINGS][0] == b"my edits"


def backups(local):
    return [p.read_bytes() for p in (local.parents[1] / SYNC_BACKUPS).rglob("*") if p.is_file()]


def test_each_cloud_has_its_own_record(local):
    """A copy on another cloud isn't a change to the one this folder was synced with."""
    ours, other = FakeCloud(), FakeCloud(name="other")
    write(local, b"latest work", days=-1)
    ours.sync()
    other.put(SETTINGS, b"old", days=-300)
    with pytest.raises(SyncConflict):
        other.sync()
    other.sync(keep_cloud=True)
    assert local.read_bytes() == b"old" and backups(local) == [b"latest work"]
    ours.sync()  # its record was kept: only this side changed
    assert ours.files[SETTINGS][0] == b"old"


def test_it_says_what_it_will_do_first(local, capsys):
    cloud = FakeCloud()
    write(local, b"{}")
    cloud.put("us/nc/place/geo/new.parquet", b"new", days=0)
    cloud.upload_file = lambda *_: print("UPLOADING")
    cloud.sync()
    out = capsys.readouterr().out
    assert "ours, folder us/nc/place/, read and write: 1 upload, 1 download" in out
    assert out.index("download  geo/new.parquet") < out.index("UPLOADING") and "upload    settings.json" in out


def test_ignored_files_are_neither_uploaded_nor_downloaded(local):
    cloud = FakeCloud()
    write(local.parent / "private.csv", b"mine")
    (local.parent / "osm").mkdir()
    write(local.parent / "osm/streets.parquet", b"streets")
    cloud.put("us/nc/place/big.pdf", b"pdf", days=0)
    cloud.sync_files("us-nc-place", "in", "us/nc/place/", ignore_paths=["private.csv", "osm", "*.pdf"])
    assert cloud.uploads == [] and not (local.parent / "big.pdf").exists()


def test_places_are_told_apart_and_hold_no_secrets():
    pytest.importorskip("azure.storage.blob")
    pytest.importorskip("huggingface_hub")
    from openavmkit.cloud.azure import AzureAnonymousService, AzureCredentials, AzureService
    from openavmkit.cloud.huggingface import HuggingFaceCredentials, HuggingFaceService

    key = "c2VjcmV0"
    login = AzureCredentials(f"DefaultEndpointsProtocol=https;AccountName=acme;AccountKey={key};EndpointSuffix=core.windows.net")
    private = AzureService(login, "data", "read_write").place()
    url = "https://acme.blob.core.windows.net/data"
    assert AzureAnonymousService(f"{url}?sig={key}", "read_only").place() == private  # the same container
    places = [private, AzureService(login, "other", "read_write").place()]
    places += [HuggingFaceService(HuggingFaceCredentials(key), r, "read_only").place() for r in ("me/a", "me/b")]
    assert len(set(places)) == 4 and not any(key in p for p in places)


@pytest.mark.parametrize("cut_off", ["error", "short"])
@pytest.mark.parametrize("had_one", [True, False])
def test_a_download_that_is_cut_off_changes_nothing(local, cut_off, had_one):
    cloud = FakeCloud()
    if had_one:
        write(local, b"good", days=-5)
    cloud.put(SETTINGS, b"a longer, newer file", days=0)
    cloud.cut_off = cut_off
    with pytest.raises(OSError):  # ConnectionError is one
        cloud.sync(keep_cloud=True)
    assert (local.read_bytes() == b"good") if had_one else not local.exists()
    assert sorted(p.name for p in local.parents[1].iterdir()) == ["in"]  # nothing left behind

    cloud.cut_off = None
    cloud.sync(keep_cloud=True)
    assert local.read_bytes() == b"a longer, newer file" and cloud.uploads == []


def test_a_dry_run_changes_nothing(local):
    cloud = FakeCloud()
    write(local, b"mine", days=-5)
    cloud.put(SETTINGS, b"theirs", days=0)
    cloud.put("us/nc/place/geo/new.parquet", b"new", days=0)
    cloud.sync(dry_run=True, keep_cloud=True)
    assert local.read_bytes() == b"mine" and cloud.uploads == []
    assert not (local.parents[1] / SYNC_RECORD).exists() and not (local.parents[1] / SYNC_BACKUPS).exists()


def test_hugging_face_lists_every_file(monkeypatch):
    """The listing can be read only once, so looking at its first entry lost it."""
    pytest.importorskip("huggingface_hub")
    from types import SimpleNamespace

    from huggingface_hub.errors import EntryNotFoundError

    from openavmkit.cloud import huggingface as hf

    service = hf.HuggingFaceService(hf.HuggingFaceCredentials("token"), "me/data", "read_only")
    names = ["us/nc/place/a.csv", "us/nc/place/geo/b.parquet"]

    def tree(**kwargs):
        yield from (SimpleNamespace(rfilename=n, size=3, last_commit=SimpleNamespace(date=NOW)) for n in names)

    def nothing_there(**kwargs):
        raise EntryNotFoundError("404")
        yield

    monkeypatch.setattr(service.api, "list_repo_tree", tree)
    assert [f.name for f in service.list_files("us/nc/place/")] == names
    monkeypatch.setattr(service.api, "list_repo_tree", nothing_there)
    assert service.list_files("us/nc/place/") == []


@pytest.fixture
def sftp_server(tmp_path):
    """A real SFTP server on this computer. Its root is a folder, and people log in to /home."""
    paramiko = pytest.importorskip("paramiko")
    import socket
    import threading

    root = tmp_path / "server"
    (root / "home").mkdir(parents=True)

    class Login(paramiko.ServerInterface):
        def check_auth_password(self, username, password):
            return paramiko.AUTH_SUCCESSFUL

        def get_allowed_auths(self, username):
            return "password"

        def check_channel_request(self, kind, chanid):
            return paramiko.OPEN_SUCCEEDED

    class Files(paramiko.SFTPServerInterface):
        def real(self, path):
            return str(root) + os.path.normpath(os.path.join("/home", path))

        def canonicalize(self, path):
            return os.path.normpath(os.path.join("/home", path))

        def _try(self, action):
            try:
                return action()
            except OSError as e:
                return paramiko.SFTPServer.convert_errno(e.errno)

        def list_folder(self, path):
            p = self.real(path)
            return self._try(lambda: [paramiko.SFTPAttributes.from_stat(os.stat(os.path.join(p, n)), n) for n in os.listdir(p)])

        def stat(self, path):
            return self._try(lambda: paramiko.SFTPAttributes.from_stat(os.stat(self.real(path))))

        def mkdir(self, path, attr):
            return self._try(lambda: os.mkdir(self.real(path)) or paramiko.SFTP_OK)

        def open(self, path, flags, attr):
            def start():
                f = os.fdopen(os.open(self.real(path), flags, 0o644), "wb" if flags & os.O_WRONLY else "rb")
                handle = paramiko.SFTPHandle(flags)
                handle.filename, handle.readfile, handle.writefile = path, f, f
                handle.stat = lambda: paramiko.SFTPAttributes.from_stat(os.fstat(f.fileno()))
                return handle

            return self._try(start)

    listener = socket.create_server(("127.0.0.1", 0))
    key = paramiko.RSAKey.generate(2048)
    transports = []

    def serve():
        connection, _ = listener.accept()
        transport = paramiko.Transport(connection)
        transports.append(transport)
        transport.add_server_key(key)
        transport.set_subsystem_handler("sftp", paramiko.SFTPServer, Files)
        transport.start_server(server=Login())

    threading.Thread(target=serve, daemon=True).start()
    yield root, listener.getsockname()[1]
    for transport in transports:
        transport.close()
    listener.close()


@pytest.mark.skipif(os.name == "nt", reason="the test's server needs POSIX paths")
@pytest.mark.parametrize("base, folder", [("/data", "data"), ("./openavmkit", "home/openavmkit")])
def test_sftp_syncs_the_folders_inside(local, sftp_server, base, folder):
    from openavmkit.cloud.sftp import SFTPCredentials, SFTPService

    root, port = sftp_server
    remote = root / folder / "us/nc/place"
    (remote / "geo/deep").mkdir(parents=True)
    (remote / "settings.json").write_bytes(b"{}")
    (remote / "geo/deep/zoning.parquet").write_bytes(b"zoning")
    (local.parent / "osm").mkdir()
    write(local.parent / "osm" / "streets.parquet", b"streets")

    with SFTPService(SFTPCredentials("127.0.0.1", port, "me", "secret"), "read_write", base) as service:
        service.sync_files("us-nc-place", "in", "us/nc/place/", ignore_paths=[])
        assert (local.parent / "geo/deep/zoning.parquet").read_bytes() == b"zoning"
        assert (remote / "osm/streets.parquet").read_bytes() == b"streets"
        write(local.parent / "geo/deep/zoning.parquet", b"rezoned")
        service.sync_files("us-nc-place", "in", "us/nc/place/", ignore_paths=[])
        assert (remote / "geo/deep/zoning.parquet").read_bytes() == b"rezoned"
        assert service.place() == f"sftp:me@127.0.0.1:{port}/{base}"


# The data source: only ever where the user says, whatever the locality is called

COUNTY = "us-nc-guilford"  # an example, and a real county with data of its own
REMOTE = "us/nc/guilford/settings.json"
NOTEBOOK = Path(__file__).parents[1] / "notebooks/pipeline/01-assemble.ipynb"


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A new computer: an empty locality folder. Downloading the example writes one file, dated now."""
    def get_example(locality, folder, verbose=False):
        if not Path(folder, "settings.json").exists():
            Path(folder, "settings.json").write_text("the public example")

    monkeypatch.chdir(tmp_path)
    (tmp_path / "in").mkdir()
    monkeypatch.setattr(examples, "get_example", get_example)
    for key in ("AZURE_ACCESS", "AZURE_STORAGE_CONNECTION_STRING", "HF_ACCESS", "SFTP_ACCESS"):
        monkeypatch.delenv(key, raising=False)
    return tmp_path


@pytest.fixture
def county_cloud(folder, monkeypatch):
    cloud = FakeCloud()
    cloud.put(REMOTE, b"the county's own", days=-5)
    (folder / "cloud.json").write_text(json.dumps({"type": "azure", "access": "read_write"}))
    monkeypatch.setattr(clouds, "init", lambda *_, **__: cloud)
    return cloud


@pytest.mark.parametrize("source", [None, "", "cloud"])
def test_it_has_to_be_said(folder, source):
    with pytest.raises(ValueError, match="(?s)example.*my_cloud.*local"):
        pipeline.get_data(COUNTY, source)
    assert not list((folder / "in").iterdir())


def test_a_county_that_is_an_example_gets_its_own_data_on_a_new_computer(folder, county_cloud):
    """The example was downloaded first, looked newer, and was uploaded over the county's data."""
    pipeline.get_data(COUNTY, "my_cloud")
    assert (folder / "in/settings.json").read_text() == "the county's own"
    assert county_cloud.files[REMOTE][0] == b"the county's own" and county_cloud.uploads == []


def test_the_example_never_replaces_a_countys_data(folder, county_cloud):
    """Even in a folder that the example was downloaded to before."""
    settings = json.loads((folder / "cloud.json").read_text())
    (folder / "cloud.json").unlink()
    pipeline.get_data(COUNTY, "example")
    (folder / "cloud.json").write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="cloud.json"):
        pipeline.get_data(COUNTY, "example")
    with pytest.raises(SyncConflict):
        pipeline.get_data(COUNTY, "my_cloud")
    assert county_cloud.files[REMOTE][0] == b"the county's own" and county_cloud.uploads == []


def test_a_copy_of_an_example_can_start_a_cloud_of_your_own(folder, county_cloud):
    county_cloud.files.clear()
    (folder / "in/settings.json").write_text("from the example")
    (folder / "in" / examples._RECORD).write_text("{}")
    pipeline.get_data(COUNTY, "my_cloud")
    assert county_cloud.uploads == [REMOTE]


def test_the_example_is_only_for_examples(folder):
    with pytest.raises(ValueError, match="isn't one"):
        pipeline.get_data("us-zz-nowhere", "example")


def test_my_cloud_needs_a_cloud(folder):
    with pytest.raises(FileNotFoundError, match="cloud.json"):
        pipeline.get_data(COUNTY, "my_cloud")
    assert not list((folder / "in").iterdir())


def test_local_touches_nothing(folder, county_cloud):
    with pytest.raises(FileNotFoundError, match="settings.json"):
        pipeline.get_data(COUNTY, "local")
    (folder / "in/settings.json").write_text("mine")
    pipeline.get_data(COUNTY, "local")
    assert (folder / "in/settings.json").read_text() == "mine" and county_cloud.uploads == []


def test_the_notebook_does_not_choose_for_you():
    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    assert "data_source = None" in cells[0].splitlines()
    assert [c for c in cells if "get_example(" in c or "cloud_sync(" in c] == []


@pytest.mark.parametrize("env, said, result", [
    (None, None, "has to say"), ("read_write", None, "has to say"), (None, "write", "has to say"),
    ("read_only", "read_write", "says read_only"), (None, "read_write", "read_write"), ("read_write", "read_only", "read_only"),
])
def test_each_locality_says_whether_it_may_upload(folder, monkeypatch, env, said, result):
    """The .env file covers every locality, so it can't be what allows one to upload."""
    pytest.importorskip("azure.storage.blob")
    monkeypatch.setenv("AZURE_STORAGE_CONNECTION_STRING",
                       "DefaultEndpointsProtocol=https;AccountName=acme;AccountKey=c2VjcmV0;EndpointSuffix=core.windows.net")
    if env:
        monkeypatch.setenv("AZURE_ACCESS", env)
    settings = {"type": "azure", "azure_storage_container_name": "data"} | ({"access": said} if said else {})
    if result in ("read_only", "read_write"):
        service = clouds.init(False, settings)
        assert service.access == result and service.write == (result == "read_write")
    else:
        with pytest.raises(ValueError, match=result):
            clouds.init(False, settings)


@pytest.mark.parametrize("logged_in", [True, False])
def test_a_public_container_can_be_read_with_or_without_a_login_for_another(folder, monkeypatch, logged_in):
    pytest.importorskip("azure.storage.blob")
    if logged_in:
        monkeypatch.setenv("AZURE_STORAGE_CONNECTION_STRING",
                           "DefaultEndpointsProtocol=https;AccountName=acme;AccountKey=c2VjcmV0;EndpointSuffix=core.windows.net")
    settings = {"type": "azure", "access": "read_only", "azure_storage_container_url": "https://other.blob.core.windows.net/public"}
    assert clouds.init(False, settings).place() == "azure:other.blob.core.windows.net/public"
    with pytest.raises(ValueError):
        clouds.init(False, settings | {"access": "read_write"})
