# This file lets us abstract remote storage services (Azure, AWS, etc.) into a common interface
import fnmatch
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime
from typing import Literal

CloudType = Literal[
    "azure",
    "huggingface",
    "sftp",
    # In the future we'll add more types here:
    # "aws",
    # "gcp"
]

CloudAccess = Literal["read_only", "read_write"]

# Both are kept beside the synced folder, not in it, so that they are never synced themselves
SYNC_RECORD = ".cloud-sync.json"
SYNC_BACKUPS = "cloud_sync_backups"


class CloudFile:
    """Base class that represents a file stored on a remote cloud storage service"""

    def __init__(self, name: str, last_modified_utc: datetime, size: int):
        """Initialize a CloudFile object

        Attributes
        ----------
        name : str
            The filename
        last_modified_utc : datetime
            The last modified date of the file, in UTC
        size : int
            The size of the file, in bytes
        """
        self.name = _fix_path_slashes(name)
        self.last_modified_utc = last_modified_utc
        self.size = size


class CloudCredentials:
    """Authentication credentials for a cloud storage service"""

    def __init__(self):
        pass


class CloudService:
    """Provides a unified interface for different cloud storage services

    Attributes
    ----------
    cloud_type : CloudType
        Which cloud service it is ("azure", "huggingface", "sftp", etc.)
    access : CloudAccess
        What kind of access/permission ("read_only", "read_write")
    credentials : CloudCredentials
        Authentication credentials
    verbose : bool, optional
        Whether to produce verbose output. Default is False.

    """

    def __init__(
        self,
        cloud_type: CloudType,
        credentials: CloudCredentials,
        access: CloudAccess,
        verbose: bool = False,
    ):
        """Initialize a CloudService object

        Attributes
        ----------
        cloud_type : CloudType
            Which cloud service it is ("azure", "huggingface", "sftp", etc.)
        access : CloudAccess
            What kind of access/permission ("read_only", "read_write")
        credentials : CloudCredentials
            Authentication credentials
        verbose : bool, optional
            Whether to produce verbose output. Default is False.
        """
        self.cloud_type = cloud_type
        self.access = access
        self.write = access == "read_write"
        self.credentials = credentials
        self.verbose = verbose
        pass

    def place(self) -> str:
        """Which storage this is, without any password or key. A sync record holds only for the place it was made with."""
        return self.cloud_type

    def list_files(self, remote_path: str) -> list[CloudFile]:
        """List all the files at the given path on the cloud storage service

        Parameters
        ----------
        remote_path : str
            Path on the remote service you want to query

        Returns
        -------
        list[CloudFile]
            A listing of all the files contained within the queried path on the remote cloud storage service
        """
        pass

    def download_file(self, remote_file: CloudFile, local_file_path: str):
        """Download a remote file from the cloud storage service

        Parameters
        ----------
        remote_file : CloudFile
            The file to download
        local_file_path : str
            The path on your local computer you want to save the remote file to
        """
        r = os.path.basename(remote_file.name)
        l = os.path.basename(local_file_path)
        if r != l:
            raise ValueError(f"Remote path '{r}' does not match local path '{l}'.")

    def upload_file(self, remote_file_path: str, local_file_path: str):
        """Upload a local file to the cloud storage service

        Parameters
        ----------
        remote_file_path : str
            The remote path on the cloud storage service you want to upload your local file to
        local_file_path : str
            The local path to the file on your local computer that you want to upload
        """
        if not self.write:
            raise ValueError("Access denied. This service does not have write access.")
        r = os.path.basename(remote_file_path)
        l = os.path.basename(local_file_path)
        if r != l:
            raise ValueError(f"Remote path '{r}' does not match local path '{l}'.")

    def sync_files(
        self,
        locality: str,
        local_folder: str,
        remote_folder: str,
        dry_run: bool = False,
        verbose: bool = False,
        ignore_paths: list[str] = None,
        keep_mine: bool | list[str] = False,
        keep_cloud: bool | list[str] = False,
    ):
        """Synchronize files between your local computer and the cloud storage service.

        What each file was when it was last synced with this cloud is recorded beside ``local_folder``. A file that is only on
        one side, or was changed on one side only, is copied to the other. If any file was changed on both sides, or the two
        copies differ and were never synced, nothing is copied at all: it raises `SyncConflict`, which names them, until you
        say which copy to keep. Dates are never used to decide. What it is going to do is printed before it does it.

        Parameters
        ----------
        locality : str
            Unique identifier for a locality/project
        local_folder : str
            Path on your local computer
        remote_folder : str
            Path on the remote cloud storage service
        dry_run : bool
            Prints all the operations that would have run, but does not actually execute them
        verbose : bool, optional
            Whether to also print the files that need nothing. Default is False.
        ignore_paths : list[str], optional
            List of paths that should NOT be synchronized. Anything within a matching directory will be skipped over.
        keep_mine : bool | list[str], optional
            Files in conflict for which to keep the local copy, such as ``["settings.json"]``, or True for all of them. With
            write access it replaces the cloud's. Default is False.
        keep_cloud : bool | list[str], optional
            Files in conflict for which to take the cloud's copy, or True for all of them. The local one is saved in
            ``cloud_sync_backups`` first. Default is False.
        """
        if keep_mine is True and keep_cloud is True:
            raise ValueError("keep_mine and keep_cloud can't both be True: name the files for at least one of them")
        folder = _fix_path_slashes(remote_folder).rstrip("/") + "/"
        record = _SyncRecord(local_folder, self.place())
        remote = self._remote_files(folder, ignore_paths)
        local = _local_files(local_folder, folder, ignore_paths)

        def changed(name):
            """Whether each side changed since the last sync. Without a record, both might have."""
            if not record.knows(name):
                return True, True
            return record.local_changed(name, local[name]), record.remote_changed(remote[name])

        both = {n: changed(n) for n in remote if n in local}
        # Two copies that might differ, but have the same size, are often the same file
        alike = [n for n, c in both.items() if c == (True, True) and os.path.getsize(local[n]) == remote[n].size]
        if alike:
            size = sum(remote[n].size for n in alike)
            print(f"Comparing {len(alike)} files with the cloud's ({size / 1e6:,.1f} MB)...")
        same = {n for n in alike if self._same_contents(remote[n], local[n], local_folder)}

        # Work out everything first, so that it can be shown, and so that a conflict stops it before anything is copied
        uploads, downloads, backups, accepted, unchanged, conflicts = [], [], set(), [], [], []
        for name in sorted(remote.keys() | local.keys()):
            short = name[len(folder):]
            if name not in local:
                downloads.append(name)
            elif name not in remote:
                (uploads if self.write else unchanged).append(name)
            elif name in same:
                unchanged.append(name)
            else:
                mine, theirs = both[name]
                if mine and theirs:
                    if _listed(short, keep_mine) and _listed(short, keep_cloud):
                        if keep_mine is not True and keep_cloud is not True:
                            raise ValueError(f"'{short}' is in both keep_mine and keep_cloud")
                        mine_wins = keep_cloud is True  # the one that names it goes before the one for all the rest
                    elif _listed(short, keep_mine) or _listed(short, keep_cloud):
                        mine_wins = _listed(short, keep_mine)
                    else:
                        conflicts.append(short)
                        continue
                    if not mine_wins:
                        downloads.append(name)
                        backups.add(name)
                    elif self.write:
                        uploads.append(name)
                    else:
                        accepted.append(name)
                elif mine:
                    (uploads if self.write else unchanged).append(name)
                elif theirs:
                    downloads.append(name)
                else:
                    unchanged.append(name)

        def count(n, what):
            return f"{n} {what}{'' if n == 1 else 's'}"

        print(
            f"Cloud: {self.place()}, folder {folder}, {'read and write' if self.write else 'read only'}: "
            f"{count(len(uploads), 'upload')}, {count(len(downloads), 'download')}, {len(unchanged) + len(accepted)} to leave as they are"
            + (f", {count(len(conflicts), 'conflict')}" if conflicts else "")
        )
        if conflicts:
            raise SyncConflict(conflicts, self.write)
        for name in uploads:
            print(f"  upload    {name[len(folder):]}")
        for name in downloads:
            print(f"  download  {name[len(folder):]}" + ("  (yours is backed up first)" if name in backups else ""))
        if verbose:
            for name in unchanged + accepted:
                print(f"  leave     {name[len(folder):]}")
        if dry_run:
            print("This was a dry run: nothing was copied.")
            return

        for name in same:
            record.synced(remote[name], local[name])
        for name in accepted:
            record.accepted(remote[name])
        for name in downloads:
            path = _fix_path_slashes(os.path.join(local_folder, name[len(folder):]))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self._download_whole(remote[name], path, local_folder, backup=name in backups)
            record.synced(remote[name], path)
        for name in uploads:
            record.forget(name)
            self.upload_file(name, local[name])
        if uploads:
            # The cloud sets an uploaded file's date, so ask for it
            for file in self.list_files(folder):
                if file.name in uploads:
                    record.synced(file, local[file.name])

    def _remote_files(self, folder: str, ignore_paths: list[str] | None) -> dict[str, CloudFile]:
        """The files in a folder on the cloud, by their full name there."""
        files = {f.name: f for f in self.list_files(folder) if f.name.startswith(folder) and f.name != folder}
        # Some storage lists each folder as an empty file
        folders = {n[:i] for n in files for i, letter in enumerate(n) if letter == "/"}
        return {
            n: f for n, f in files.items()
            if n not in folders and not n.endswith("/") and not _should_ignore(n[len(folder):], n, ignore_paths)
        }

    def _same_contents(self, file: CloudFile, local_file_path: str, local_folder: str) -> bool:
        with tempfile.TemporaryDirectory(prefix=".cloud-sync-", dir=_beside(local_folder)) as folder:
            return _sha256(self._fetch(file, folder)) == _sha256(local_file_path)

    def _fetch(self, file: CloudFile, folder: str) -> str:
        """Download a file into a temporary folder, and check that all of it arrived."""
        part = os.path.join(folder, os.path.basename(file.name))
        self.download_file(file, part)
        size = os.path.getsize(part)
        if size != file.size:
            raise IOError(
                f"Download of '{file.name}' was cut off: got {size:,} of {file.size:,} bytes. Your local copy is unchanged; sync again."
            )
        return part

    def _download_whole(self, file: CloudFile, local_file_path: str, local_folder: str, backup: bool = False):
        """Download a file, and put it in place only once all of it has arrived.

        A download that fails leaves the local file as it was.
        """
        beside = _beside(local_folder)
        with tempfile.TemporaryDirectory(prefix=".cloud-sync-", dir=beside) as folder:
            part = self._fetch(file, folder)
            if backup:
                when = datetime.now().strftime("%Y-%m-%d_%H%M%S_%f")
                kept = os.path.join(beside, SYNC_BACKUPS, when, os.path.relpath(local_file_path, local_folder))
                os.makedirs(os.path.dirname(kept), exist_ok=True)
                shutil.copy2(local_file_path, kept)
                print(f"Your copy of '{local_file_path}' is saved in '{_fix_path_slashes(kept)}'.")
            os.replace(part, local_file_path)


class SyncConflict(Exception):
    """Files differ here and on the cloud, and nothing says which copy to keep. Nothing was copied.

    Attributes
    ----------
    files : list[str]
        The files, by their path inside the locality's input folder
    """

    def __init__(self, files: list[str], write: bool):
        self.files = files
        mine = "replaces the cloud's with yours" if write else "keeps yours; the cloud's stays as it is"
        super().__init__(
            "Your copy and the cloud's are different, and both were changed since the last sync or they were never synced. "
            f"Nothing was copied. The files: {', '.join(files)}.\nSay which copy to keep:\n"
            f"  cloud_sync(locality, keep_mine={files[:1]})   {mine}\n"
            f"  cloud_sync(locality, keep_cloud={files[:1]})  takes the cloud's, and saves yours in {SYNC_BACKUPS}/\n"
            "You can name several files, use both at once, or give True for all of them."
        )


class _SyncRecord:
    """What each file was, here and on the cloud, when it was last synced. Each cloud the folder is synced with has its own."""

    def __init__(self, local_folder: str, place: str):
        self.path = os.path.join(os.path.dirname(os.path.realpath(local_folder)), SYNC_RECORD)
        try:
            with open(self.path, encoding="utf-8") as f:
                self.places = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            self.places = {}
        self.files = self.places.setdefault(place, {})

    def knows(self, name: str) -> bool:
        return name in self.files

    def remote_changed(self, file: CloudFile) -> bool:
        was = self.files[file.name]
        return [file.last_modified_utc.isoformat(), file.size] != [was["remote_modified"], was["remote_size"]]

    def local_changed(self, name: str, local_file_path: str) -> bool:
        was = self.files[name]
        stat = os.stat(local_file_path)
        if [stat.st_mtime_ns, stat.st_size] == [was["local_mtime_ns"], was["local_size"]]:
            return False
        return _sha256(local_file_path) != was["sha256"]

    def synced(self, file: CloudFile, local_file_path: str):
        stat = os.stat(local_file_path)
        self.files[file.name] = {
            "remote_modified": file.last_modified_utc.isoformat(),
            "remote_size": file.size,
            "local_mtime_ns": stat.st_mtime_ns,
            "local_size": stat.st_size,
            "sha256": _sha256(local_file_path),
        }
        self._save()

    def accepted(self, file: CloudFile):
        """The cloud's copy was seen, and the local one kept instead, without write access to replace it."""
        self.files[file.name] = {
            "remote_modified": file.last_modified_utc.isoformat(), "remote_size": file.size,
            "local_mtime_ns": None, "local_size": None, "sha256": None,
        }
        self._save()

    def forget(self, name: str):
        if self.files.pop(name, None):
            self._save()

    def _save(self):
        # Saved after every file, so that a sync that stops part way keeps what it did
        with open(self.path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(self.places, f, indent=1)
        os.replace(self.path + ".tmp", self.path)


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _local_files(local_folder: str, folder: str, ignore_paths: list[str] | None) -> dict[str, str]:
    """The files in the local folder, by the name each has (or would have) on the cloud."""
    found = {}
    for root, _, files in os.walk(local_folder):
        for file in files:
            path = _fix_path_slashes(os.path.join(root, file))
            rel = _fix_path_slashes(os.path.relpath(path, local_folder))
            if not _should_ignore(rel, folder + rel, ignore_paths):
                found[folder + rel] = path
    return found


def _should_ignore(rel_path: str, remote_path: str, ignore_paths: list[str] | None) -> bool:
    """Whether a file matches a pattern, is in a folder that does, or has the text anywhere in its path."""
    for pattern in [p.strip() for p in ignore_paths or []]:
        if pattern and any(fnmatch.fnmatch(p, pattern) or pattern in p for p in (rel_path, remote_path)):
            return True
    return False


def _listed(file: str, keep: bool | list[str]) -> bool:
    return keep if isinstance(keep, bool) else file in [_fix_path_slashes(k).removeprefix("in/") for k in keep]


def _beside(local_folder: str) -> str:
    return os.path.dirname(os.path.realpath(local_folder))


def _fix_path_slashes(path: str):
    return path.replace("\\", "/")
