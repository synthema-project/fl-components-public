"""MSI reads configuration through FL API using server-side catalogue credentials."""
import hashlib
import json
from unittest.mock import Mock

from fastapi import HTTPException
import pytest
import requests

from restapi.helpers import model_configuration as helper


def published():
    documents = {'metadata': {'use_case': 'AML', 'variables': [{'name': 'sex'}]},
                 'evaluation': {'utility_evaluation': {}, 'privacy_evaluation': {}}}
    version = hashlib.sha256(json.dumps(documents, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {'version': version, 'documents': documents, 's3_uris': {'metadata': 'private-location'}}


@pytest.fixture
def lookup(monkeypatch):
    monkeypatch.setattr(helper.config, 'DATA_CATALOGUE_URL', 'http://internal-catalogue/')
    monkeypatch.setattr(helper, 'catalogue_headers', Mock(return_value={'Authorization': 'Bearer service-token'}))
    response = Mock(status_code=200)
    response.json.return_value = published()
    get = Mock(return_value=response)
    monkeypatch.setattr(helper.requests, 'get', get)
    return get, response


@pytest.mark.parametrize('pinned', [False, True])
def test_published_pair_uses_service_auth_and_filters_storage_details(lookup, pinned):
    get, _ = lookup
    payload = published()
    version = payload['version'] if pinned else None
    assert helper.model_configuration('AML', version) == {
        'version': payload['version'], 'documents': payload['documents']}
    get.assert_called_once_with('http://internal-catalogue/evaluation-configurations/AML',
                               params={'version': version} if version else {},
                               headers={'Authorization': 'Bearer service-token'}, timeout=30)


@pytest.mark.parametrize('use_case,version', [('other', None), ('AML', 'invalid')])
def test_invalid_selection_rejected_before_upstream_call(lookup, use_case, version):
    with pytest.raises(HTTPException) as error:
        helper.model_configuration(use_case, version)
    assert error.value.status_code == 422
    lookup[0].assert_not_called()


def test_missing_configuration_returns_404(lookup):
    lookup[1].status_code = 404
    with pytest.raises(HTTPException) as error:
        helper.model_configuration('AML')
    assert error.value.status_code == 404


def test_upstream_outage_returns_503(lookup):
    lookup[0].side_effect = requests.ConnectionError('unavailable')
    with pytest.raises(HTTPException) as error:
        helper.model_configuration('AML')
    assert error.value.status_code == 503


def test_missing_catalogue_configuration_returns_503(lookup, monkeypatch):
    monkeypatch.setattr(helper.config, 'DATA_CATALOGUE_URL', '')
    with pytest.raises(HTTPException) as error:
        helper.model_configuration('AML')
    assert error.value.status_code == 503
    lookup[0].assert_not_called()


@pytest.mark.parametrize('payload', [[], {}, {**published(), 'version': 'wrong'},
                                    {'documents': {'metadata': {}, 'evaluation': {}}}])
def test_invalid_upstream_response_returns_502(lookup, payload):
    lookup[1].json.return_value = payload
    with pytest.raises(HTTPException) as error:
        helper.model_configuration('AML')
    assert error.value.status_code == 502


def test_configuration_route_requires_login_and_forwards_version(lookup):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from restapi.auth import get_mock_user, require_authentication
    from restapi.routers.mlflow_router import router

    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    url = '/mlflow/models/configuration/AML'
    assert client.get(url).status_code in {401, 403}
    lookup[0].assert_not_called()
    app.dependency_overrides[require_authentication] = get_mock_user
    version = published()['version']
    response = client.get(url, params={'version': version})
    assert response.status_code == 200
    assert response.json()['version'] == version
    assert lookup[0].call_args.kwargs['params'] == {'version': version}
