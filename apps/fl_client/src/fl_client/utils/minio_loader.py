import io
import json
import os
from urllib.parse import urlparse
from minio import Minio
from pandas import DataFrame


def _minio_settings(storage: str = "central") -> dict:
    if storage not in {"local", "central"}:
        raise ValueError("MinIO storage must be local or central")
    prefix = f"MINIO_{storage.upper()}_"
    scoped_endpoint = os.getenv(prefix + "ENDPOINT")
    endpoint = scoped_endpoint or os.getenv("MINIO_ENDPOINT")
    if not endpoint:
        raise RuntimeError(f"{prefix}ENDPOINT (or legacy MINIO_ENDPOINT) must be configured")
    # Never silently send legacy/local credentials to a newly configured host.
    if scoped_endpoint:
        access_key = os.getenv(prefix + "ACCESS_KEY")
        secret_key = os.getenv(prefix + "SECRET_KEY")
        if not access_key or not secret_key:
            raise RuntimeError(f"{prefix}ACCESS_KEY and {prefix}SECRET_KEY must be configured")
    else:
        access_key = os.getenv("MINIO_ACCESS_KEY")
        secret_key = os.getenv("MINIO_SECRET_KEY")
    return {
        "endpoint": endpoint.removeprefix("http://").removeprefix("https://").rstrip("/"),
        "access_key": access_key,
        "secret_key": secret_key,
        "secure": os.getenv(prefix + "SECURE", os.getenv("MINIO_SECURE", "true")).lower() == "true",
    }


def _get_minio_client(storage: str = "central") -> Minio:
    return Minio(**_minio_settings(storage))


def _object_url(bucket: str, key: str) -> str:
    settings = _minio_settings("central")
    scheme = "https" if settings["secure"] else "http"
    return f"{scheme}://{settings['endpoint']}/{bucket}/{key}"


def _local_bucket() -> str:
    return os.getenv("MINIO_LOCAL_BUCKET") or os.getenv("MINIO_BUCKET_NAME", "data-annotation")


def upload_dataframe(data: DataFrame, *, use_case: str, model_name: str, node_name: str) -> str:
    """Upload generated data and return its stable object-storage URI."""
    bucket = os.getenv("MINIO_SYNTHETIC_BUCKET", "synthetic-data-for-inference")
    key = f"{use_case}/{model_name}/{node_name}/synthetic_data.csv"
    payload = data.to_csv(index=False).encode("utf-8")
    client = _get_minio_client()
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)
    client.put_object(bucket, key, io.BytesIO(payload), length=len(payload), content_type="text/csv")
    return _object_url(bucket, key)


def upload_json(payload: dict, *, use_case: str, model_name: str, node_name: str, filename: str) -> str:
    """Upload a JSON contract beside generated data and return its object URI."""
    bucket = os.getenv("MINIO_SYNTHETIC_BUCKET", "synthetic-data-for-inference")
    key = f"{use_case}/{model_name}/{node_name}/{filename}"
    encoded = json.dumps(payload, indent=2).encode("utf-8")
    client = _get_minio_client()
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)
    client.put_object(bucket, key, io.BytesIO(encoded), length=len(encoded), content_type="application/json")
    return _object_url(bucket, key)


def upload_html(html: str, *, use_case: str, model_name: str, node_name: str,
               filename: str) -> str:
    """Upload a validation report; the validator may later be supplied privately."""
    bucket = os.getenv("MINIO_SYNTHETIC_BUCKET", "synthetic-data-for-inference")
    key = f"{use_case}/{model_name}/{node_name}/{filename}"
    payload = html.encode("utf-8")
    client = _get_minio_client()
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)
    client.put_object(bucket, key, io.BytesIO(payload), length=len(payload), content_type="text/html")
    return _object_url(bucket, key)


def download_object(object_path: str, *, storage: str | None = None) -> str:
    """Read local datasets or central pools without taking credentials from a URI.

    Canonical s3:// synthetic/report bucket URIs select central storage. Legacy
    dataset URLs select local storage; callers can explicitly select either role.
    """
    parsed = urlparse(object_path if "://" in object_path else f"https://{object_path}")
    central_buckets = {
        os.getenv("MINIO_SYNTHETIC_BUCKET", "synthetic-data-for-inference"),
        os.getenv("MINIO_REPORT_BUCKET", "synthetic-validation-reports"),
    }
    if storage is None:
        storage = "central" if parsed.scheme == "s3" and parsed.netloc in central_buckets else "local"
    if parsed.scheme == "s3":
        bucket, object_name = parsed.netloc, parsed.path.lstrip("/")
    else:
        bucket = _local_bucket() if storage == "local" else os.getenv("MINIO_SYNTHETIC_BUCKET", "synthetic-data-for-inference")
        object_name = parsed.path.lstrip("/")
        if "://" not in object_path and "/" not in object_path:
            object_name = object_path
        # Accept both legacy gateway/key URLs and gateway/bucket/key URLs.
        if object_name.startswith(bucket + "/"):
            object_name = object_name[len(bucket) + 1:]
    local_filename = object_name.split("/")[-1]
    local_path = f"/tmp/{local_filename}"
    client = _get_minio_client(storage)
    client.fget_object(bucket, object_name, local_path)
    return local_path


def ensure_bucket_exists(bucket_name: str) -> None:
    client = _get_minio_client()
    found = client.bucket_exists(bucket_name)
    if not found:
        client.make_bucket(bucket_name)


def upload_file(local_path: str, bucket_name: str, object_name: str) -> None:
    """Upload a local file to MinIO/ S3-compatible storage."""
    client = _get_minio_client()
    # Ensure bucket exists
    try:
        ensure_bucket_exists(bucket_name)
    except Exception:
        # If cannot create bucket, assume it exists or raise later
        pass
    client.fput_object(bucket_name, object_name, local_path)


def publish_pending_pool(data: DataFrame, metadata: dict, evaluation: dict, *,
                         use_case: str, pool_id: str) -> dict[str, str]:
    """Publish an immutable pool using the storage-interface object contract."""
    from uuid import UUID
    from minio.commonconfig import Tags

    if use_case not in {"AML", "SCD"}:
        raise ValueError("Synthetic pools require an AML or SCD network")
    if str(UUID(pool_id)) != pool_id:
        raise ValueError("Invalid synthetic pool ID")
    bucket = os.getenv("MINIO_SYNTHETIC_BUCKET", "synthetic-data-for-inference")
    prefix = f"{use_case}/{pool_id}"
    client = _get_minio_client()
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)
    artifacts = {
        "dataset_meta.json": (json.dumps(metadata).encode(), "application/json"),
        "evaluation_config.json": (json.dumps(evaluation).encode(), "application/json"),
        # Publish CSV last: listing discovers pools by their CSV object.
        "data.csv": (data.to_csv(index=False).encode(), "text/csv"),
    }
    tags = Tags.new_object_tags()
    tags["validation_status"] = "pending"
    for filename, (payload, content_type) in artifacts.items():
        client.put_object(bucket, f"{prefix}/{filename}", io.BytesIO(payload),
                          length=len(payload), content_type=content_type,
                          tags=tags if filename == "data.csv" else None)
    return {
        "object_uri": f"s3://{bucket}/{prefix}/data.csv",
        "metadata_uri": f"s3://{bucket}/{prefix}/dataset_meta.json",
        "evaluation_uri": f"s3://{bucket}/{prefix}/evaluation_config.json",
    }


def upload_pool_report(html: str, *, object_uri: str, pool_id: str, node_name: str, kind: str) -> str:
    if kind not in {"utility", "privacy", "fidelity"}:
        raise ValueError("Unsupported report kind")
    from uuid import UUID
    from urllib.parse import quote
    uri = urlparse(object_uri)
    parts = uri.path.strip("/").split("/")
    if uri.scheme != "s3" or len(parts) != 3 or parts[1] != str(UUID(pool_id)) or parts[2] != "data.csv":
        raise ValueError("Invalid canonical pool URI for utility report")
    key = f"{parts[0]}/{pool_id}/evaluation_reports/{quote(node_name, safe='')}_{kind}.html"
    data = html.encode("utf-8")
    from fl_client.report_storage import require_private_bucket
    bucket = os.getenv('MINIO_REPORT_BUCKET', 'synthetic-validation-reports')
    client = _get_minio_client()
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)
    require_private_bucket(client, bucket)
    client.put_object(bucket, key, io.BytesIO(data), length=len(data), content_type="text/html")
    return f"s3://{bucket}/{key}"


def upload_pool_utility_report(html, **kwargs):
    return upload_pool_report(html, kind="utility", **kwargs)
