# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# For writing log messages.
import logging
# Path helps us work with file and folder locations safely.
from pathlib import Path
# Type hints for "maybe empty" values and for describing what a storage must be able to do.
from typing import Optional, Protocol

# A logger named after this file.
logger = logging.getLogger(__name__)


# Describes what any file storage must be able to do. It's a rulebook, not real code.
class ObjectStorage(Protocol):
    # True for a backend actually reachable from more than one process
    # (S3-compatible); False for LocalFilesystemStorage, where "shared" is
    # only true by accident (single dev process). Callers use this to
    # decide whether mirroring a file here is worth doing at all -- see
    # worker.py's _upload_generated_files.
    # True if many programs can reach this storage (like the cloud). False if it's just a folder on one computer.
    is_shared: bool

    # Save a file's bytes under a name (the "key").
    def write_bytes(self, key: str, data: bytes) -> None: ...

    # Read a file's bytes back by its name.
    def read_bytes(self, key: str) -> bytes: ...

    # Check if a file with that name exists.
    def exists(self, key: str) -> bool: ...


# Saves files in a normal folder on the computer. Good for your own machine and for tests.
class LocalFilesystemStorage:
    """Dev/test default. Also what a single-instance production deployment
    falls back to if no bucket is configured -- fine as long as the web and
    worker processes share a disk, which is NOT Render's default (separate
    services get separate ephemeral disks), so production should configure
    JOB_STORAGE_BUCKET."""

    # Not shared: only this one computer can see the folder.
    is_shared = False

    # Set up the storage with the folder where files go.
    def __init__(self, base_dir: Path):
        # Remember the folder's full path.
        self._base_dir = base_dir.resolve()
        # Make the folder if it isn't there yet.
        self._base_dir.mkdir(parents=True, exist_ok=True)

    # Turns a file name (key) into a real path, and makes sure it stays inside our folder.
    def _resolve(self, key: str) -> Path:
        # Build the full path and clean it up (removes tricks like "..").
        candidate = (self._base_dir / key).resolve()
        # If the path ends up outside our folder, someone is trying to sneak out.
        if self._base_dir != candidate and self._base_dir not in candidate.parents:
            # Stop with an error, so nobody can read or write files elsewhere.
            raise ValueError(f"storage key escapes base directory: {key!r}")
        # The path is safe, so give it back.
        return candidate

    # Save a file.
    def write_bytes(self, key: str, data: bytes) -> None:
        # Work out the safe path.
        path = self._resolve(key)
        # Make the folder for the file if needed.
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write the bytes to the file.
        path.write_bytes(data)

    # Read a file.
    def read_bytes(self, key: str) -> bytes:
        # Read all the bytes from the safe path.
        return self._resolve(key).read_bytes()

    # Check if a file exists.
    def exists(self, key: str) -> bool:
        # True if the file is there.
        return self._resolve(key).exists()


# Saves files in the cloud, on Amazon S3 or something that works the same way (we use Backblaze B2).
class S3CompatibleStorage:
    """Works against AWS S3 or an S3-compatible endpoint (Cloudflare R2,
    etc) by pointing endpoint_url at the provider. Credentials come from
    the standard boto3 resolution chain (explicit args here, then env vars,
    then instance role) -- see create_object_storage_from_env for the env
    vars this app reads explicitly."""

    # Shared: many servers can reach the same cloud storage.
    is_shared = True

    # Set up the connection to the cloud storage.
    def __init__(
        self,
        bucket: str,
        *,
        # The web address of the provider. Leave empty for Amazon's own.
        endpoint_url: Optional[str] = None,
        # The region of the provider.
        region_name: Optional[str] = None,
        # The access key, like a username.
        access_key: Optional[str] = None,
        # The secret key, like a password.
        secret_key: Optional[str] = None,
    ):
        # The cloud library is only needed in production, so we load it here.
        try:
            # Import boto3, the library that talks to S3.
            import boto3
        # If the library isn't installed, we explain clearly what to do.
        except ImportError as exc:  # pragma: no cover - exercised only when a bucket is configured
            # Stop with a clear error message.
            raise RuntimeError(
                "JOB_STORAGE_BUCKET is set but boto3 is not installed; add boto3 "
                "to requirements.txt / your production environment"
            ) from exc

        # Remember the bucket (the cloud "folder").
        self._bucket = bucket
        # Make the client that talks to the cloud.
        self._client = boto3.client(
            # We use the S3 style of talking.
            "s3",
            # Point it at our provider.
            endpoint_url=endpoint_url,
            # Say which region to use.
            region_name=region_name,
            # Give it the access key.
            aws_access_key_id=access_key,
            # Give it the secret key.
            aws_secret_access_key=secret_key,
        )

    # Save a file in the cloud.
    def write_bytes(self, key: str, data: bytes) -> None:
        # Upload the bytes into the bucket under that key.
        self._client.put_object(Bucket=self._bucket, Key=key, Body=data)

    # Read a file from the cloud.
    def read_bytes(self, key: str) -> bytes:
        # Ask the cloud for the file.
        response = self._client.get_object(Bucket=self._bucket, Key=key)
        # Read all its bytes and give them back.
        return response["Body"].read()

    # Check if a file is in the cloud.
    def exists(self, key: str) -> bool:
        # Try to ask for just the file's details, without downloading it.
        try:
            # Ask the cloud about the file.
            self._client.head_object(Bucket=self._bucket, Key=key)
            # It answered, so the file exists.
            return True
        # If anything goes wrong, we say the file isn't there.
        except Exception:
            # Not found (or not reachable).
            return False


# The default folder for local files: the "data/job_storage" folder inside the backend.
_DEFAULT_LOCAL_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "job_storage"


# Picks which storage to use, based on settings.
def create_object_storage_from_env(
    env: Optional[dict[str, str]] = None,
    default_local_dir: Path = _DEFAULT_LOCAL_DIR,
) -> ObjectStorage:
    # Load the os module here, only when it's needed.
    import os

    # Use the settings given to us, or the real environment settings if none were given.
    env = env if env is not None else os.environ
    # Look for the cloud bucket name.
    bucket = env.get("JOB_STORAGE_BUCKET")
    # If there's a bucket name, use the cloud.
    if bucket:
        # Write a log line saying we use the cloud.
        logger.info("Using S3-compatible object storage (bucket=%s)", bucket)
        # Make and return the cloud storage.
        return S3CompatibleStorage(
            # The name of the bucket.
            bucket=bucket,
            # The provider's web address.
            endpoint_url=env.get("JOB_STORAGE_ENDPOINT_URL"),
            # The region. "auto" if none was set.
            region_name=env.get("JOB_STORAGE_REGION", "auto"),
            # The access key.
            access_key=env.get("JOB_STORAGE_ACCESS_KEY_ID"),
            # The secret key.
            secret_key=env.get("JOB_STORAGE_SECRET_ACCESS_KEY"),
        )
    # No bucket was set, so write a log line saying we use a local folder.
    logger.info("Using local filesystem object storage (set JOB_STORAGE_BUCKET for production)")
    # Make and return the folder-based storage.
    return LocalFilesystemStorage(default_local_dir)
