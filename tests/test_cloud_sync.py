"""Cloud sync, against a cloud that is a dictionary. Dates are set by hand, so no test waits."""
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from openavmkit.cloud.base import SYNC_BACKUPS, SYNC_RECORD, CloudFile, CloudService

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
def test_my_edits_survive_a_newer_file_on_the_cloud(local, capsys, access):
    cloud = FakeCloud(access)
    cloud.put(SETTINGS, b"original", days=-9)
    cloud.sync()
    write(local, b"my edits", days=1)
    cloud.put(SETTINGS, b"theirs, newer", days=2)
    cloud.sync()
    assert local.read_bytes() == b"my edits" and cloud.files[SETTINGS][0] == b"theirs, newer"
    out = capsys.readouterr().out
    assert "Changed both here and on the cloud" in out and ("keep_mine" in out) == (access == "read_write")

    local.unlink()  # as the message says, to take the cloud's
    cloud.sync()
    assert local.read_bytes() == b"theirs, newer"


def test_their_edits_survive_my_newer_ones_unless_i_say_so(local):
    cloud = FakeCloud()
    cloud.put(SETTINGS, b"original", days=-9)
    cloud.sync()
    cloud.put(SETTINGS, b"theirs", days=1)
    write(local, b"my edits, newer", days=2)
    cloud.sync()
    assert cloud.files[SETTINGS][0] == b"theirs"
    cloud.sync(keep_mine=True)
    assert cloud.files[SETTINGS][0] == b"my edits, newer"
    cloud.sync()
    assert cloud.uploads == [SETTINGS]  # settled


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


def test_without_a_record_the_newer_wins_and_mine_is_backed_up(local):
    cloud = FakeCloud()
    write(local, b"mine", days=-5)
    cloud.put(SETTINGS, b"theirs, newer", days=0)
    cloud.sync()
    assert local.read_bytes() == b"theirs, newer"
    backups = [p for p in (local.parents[1] / SYNC_BACKUPS).rglob("*") if p.is_file()]
    assert [(p.name, p.read_bytes()) for p in backups] == [("settings.json", b"mine")]
    cloud.sync()
    assert cloud.uploads == []  # the record and the backup are not synced


def backups(local):
    return [p.read_bytes() for p in (local.parents[1] / SYNC_BACKUPS).rglob("*") if p.is_file()]


def test_files_taken_to_be_the_same_are_protected_from_then_on(local):
    """A file uploaded soon after it was edited has the same size and nearly the same date on both sides."""
    cloud = FakeCloud()
    write(local, b"original", days=-3)
    cloud.put(SETTINGS, b"original", days=-2.9)
    cloud.sync()
    cloud.put(SETTINGS, b"theirs", days=-1)
    write(local, b"my edits, newer", days=0)
    cloud.sync()
    assert cloud.files[SETTINGS][0] == b"theirs" and local.read_bytes() == b"my edits, newer"


def test_a_file_wrongly_taken_to_be_the_same_is_backed_up(local):
    cloud = FakeCloud()
    write(local, b"trials 10", days=-3)
    cloud.put(SETTINGS, b"trials 50", days=-2.9)
    cloud.sync()
    cloud.put(SETTINGS, b"theirs", days=-1)
    cloud.sync()
    assert local.read_bytes() == b"theirs" and backups(local) == [b"trials 10"]


def test_each_cloud_has_its_own_record(local):
    """An older copy on another cloud isn't a change to the one this folder was synced with."""
    ours, other = FakeCloud(), FakeCloud(access="read_only", name="other")
    write(local, b"latest work", days=-1)
    ours.sync()
    other.put(SETTINGS, b"old", days=-300)
    other.sync()
    assert local.read_bytes() == b"latest work"
    other.put(SETTINGS, b"newer", days=1)
    other.sync()
    assert local.read_bytes() == b"newer" and backups(local) == [b"latest work"]

    ours.sync()  # its record was kept: only this side changed
    assert ours.files[SETTINGS][0] == b"newer"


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
        cloud.sync()
    assert (local.read_bytes() == b"good") if had_one else not local.exists()
    assert sorted(p.name for p in local.parents[1].iterdir()) == ["in"]  # nothing left behind

    cloud.cut_off = None
    cloud.sync()
    assert local.read_bytes() == b"a longer, newer file" and cloud.uploads == []


def test_a_dry_run_changes_nothing(local):
    cloud = FakeCloud()
    write(local, b"mine", days=-5)
    cloud.put(SETTINGS, b"theirs", days=0)
    cloud.put("us/nc/place/geo/new.parquet", b"new", days=0)
    cloud.sync(dry_run=True)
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
