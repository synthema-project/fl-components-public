"""Read published model contracts through the platform's catalogue connection."""
import hashlib
import json
import re

import requests
from fastapi import HTTPException

from interfaces.catalogue_auth import catalogue_headers
from restapi import config


def model_configuration(use_case: str, version: str | None = None):
    if use_case not in {"AML", "SCD"}:
        raise HTTPException(422, "Use case must be AML or SCD")
    if version is not None and not re.fullmatch(r"[0-9a-f]{64}", version):
        raise HTTPException(422, "Configuration version must be a SHA-256 hash")
    if not config.DATA_CATALOGUE_URL:
        raise HTTPException(503, "Data catalogue is not configured")
    try:
        response = requests.get(
            config.DATA_CATALOGUE_URL.rstrip('/') + '/evaluation-configurations/' + use_case,
            params={'version': version} if version else {},
            headers=catalogue_headers(), timeout=30,
        )
        if response.status_code == 404:
            raise HTTPException(404, "Published configuration not found")
        response.raise_for_status()
    except (requests.RequestException, RuntimeError, KeyError) as error:
        raise HTTPException(503, "Unable to retrieve published configuration") from error
    try:
        payload = response.json()
    except ValueError as error:
        raise HTTPException(502, "Invalid catalogue configuration response") from error
    documents = payload.get('documents') if isinstance(payload, dict) else None
    if (not isinstance(documents, dict) or set(documents) != {'metadata', 'evaluation'}
            or not all(isinstance(value, dict) for value in documents.values())
            or documents['metadata'].get('use_case') != use_case):
        raise HTTPException(502, "Invalid catalogue configuration response")
    digest = hashlib.sha256(json.dumps(documents, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if payload.get('version') != digest or (version and version != digest):
        raise HTTPException(502, "Catalogue configuration version mismatch")
    # Do not expose catalogue storage locations or internal service configuration.
    return {'version': digest, 'documents': documents}
