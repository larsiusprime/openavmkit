import os
import json

from openavmkit.cloud.base import CloudService, CloudType, CloudAccess, CloudCredentials
from openavmkit.utilities.optional import require
from openavmkit.utilities.text import read_text

# Each cloud's own SDK is an optional extra ("cloud"), imported only when that cloud is used: importing this module
# (the pipeline does) doesn't load Azure, Hugging Face or SFTP support.
_BACKENDS = {
    "azure": ("openavmkit.cloud.azure", "azure.storage.blob", "Azure cloud storage"),
    "huggingface": ("openavmkit.cloud.huggingface", "huggingface_hub", "Hugging Face cloud storage"),
    "sftp": ("openavmkit.cloud.sftp", "paramiko", "SFTP cloud storage"),
}


def _backend(cloud_type: str):
    """The module for a cloud type, once its SDK is known to be installed."""
    if cloud_type not in _BACKENDS:
        raise ValueError(f"Unsupported cloud type: {cloud_type}")
    module, sdk, what = _BACKENDS[cloud_type]
    require(sdk, "cloud", what)
    return require(module, "cloud", what)


def load_cloud_settings(
    filepath: str = "cloud.json"
):
    """
    Load cloud settings file from disk
    
    Returns
    -------
    dict
        The cloud settings object
    """
    
    cloud : dict | None = None

    try:
        cloud = json.loads(read_text(filepath))
    except FileNotFoundError:
        cwd = os.getcwd()
        full_path = os.path.join(cwd, filepath)
        exists = os.path.exists(full_path)
        return None

    return cloud


def init(
    verbose: bool, 
    cloud_settings: dict
) -> CloudService:
    """Creates a CloudService object based on user settings.

    Attributes
    ----------
    verbose : bool
        Whether to print verbose output.
    cloud_settings : dict
        Cloud settings dictionary: the contents of cloud.json

    Returns
    -------
    Initialized CloudService object
    """
    if not cloud_settings:
        raise ValueError("No cloud settings found. Is cloud.json empty?")

    cloud_type = cloud_settings.get("type", None)
    if cloud_type is None:
        raise ValueError("cloud.json doesn't say what kind of cloud it is. Add \"type\": \"azure\", \"huggingface\" or \"sftp\"")
    cloud_type = cloud_type.lower()

    for key in cloud_settings:
        if key.lower() in ("hf_token", "azure_storage_connection_string", "sftp_password", "sftp_username"):
            raise ValueError(
                f"Sensitive credentials '{key}' should never be stored in your settings file! They should ONLY be in your local .env file!"
            )

    cloud_access = _get_cloud_access(cloud_type, cloud_settings)
    try:
        credentials = _get_creds_from_env(cloud_type)
    except ValueError:
        # Azure can be read without logging in
        if cloud_type != "azure" or cloud_access != "read_only":
            raise
        credentials = None

    if verbose:
        print(f"Initializing cloud service of type '{cloud_type}' with access '{cloud_access}'...")
    cloud_service = _init_service(cloud_type, cloud_access, credentials, cloud_settings)
    cloud_service.verbose = verbose
    return cloud_service


#######################################
# PRIVATE
#######################################


def _get_cloud_access_key(cloud_type):
    key = ""
    if cloud_type == "azure":
        key = "AZURE_ACCESS"
    elif cloud_type == "huggingface":
        key = "HF_ACCESS"
    elif cloud_type == "sftp":
        key = "SFTP_ACCESS"
    else:
        raise ValueError(f"Unsupported cloud type: {cloud_type}")
    return key


def _get_cloud_access(cloud_type: str, cloud_settings: dict) -> CloudAccess:
    """What this locality's cloud.json allows. The .env file covers every locality, so it can't grant write access."""
    env_key = _get_cloud_access_key(cloud_type)
    env = (os.getenv(env_key) or "").lower()
    access = str(cloud_settings.get("access") or "").lower()
    if access not in ("read_only", "read_write"):
        raise ValueError(
            "cloud.json has to say what this locality may do with the cloud. Add one of these to it:\n"
            '  "access": "read_only"    only download\n'
            '  "access": "read_write"   download, and upload your changes'
            + (f"\nIt used to come from {env_key} in your .env file, which says {env}." if env else "")
        )
    if access == "read_write" and env == "read_only":
        raise ValueError(
            f"cloud.json says read_write, but {env_key} in your .env file says read_only. If you mean to upload, remove {env_key} "
            "from .env: it isn't needed any more"
        )
    return access


def _get_creds_from_env(cloud_type: str) -> CloudCredentials:
    if cloud_type == "azure":
        return _backend(cloud_type).get_creds_from_env_azure()
    elif cloud_type == "huggingface":
        return _backend(cloud_type).get_creds_from_env_huggingface()
    elif cloud_type == "sftp":
        return _backend(cloud_type).get_creds_from_env_sftp()
    # Add more cloud types here as needed:
    # elif cloud_type == <SOMETHING ELSE>:
    #   return get_creds_from_something_else():
    else:
        raise ValueError(f"Unsupported cloud type: {cloud_type}")


def _init_service(
    cloud_type: CloudType,
    cloud_access: CloudAccess,
    credentials: CloudCredentials,
    cloud_settings: dict
) -> CloudService:
    if cloud_type == "azure":
        return _backend(cloud_type).init_service_azure(credentials, cloud_access, cloud_settings)
    elif cloud_type == "huggingface":
        return _backend(cloud_type).init_service_huggingface(credentials, cloud_access, cloud_settings)
    elif cloud_type == "sftp":
        return _backend(cloud_type).init_service_sftp(credentials, cloud_access)
    # Add more cloud types here as needed:
    # elif cloud_type == <SOMETHING ELSE>:
    #   return init_service_something_else(cloud_type, credentials)
    else:
        raise ValueError(f"Unsupported cloud type: {cloud_type}")
