import pytest


from app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.testing = True
    return app.test_client()


def test_health(client):
    resp = client.get('/health')
    assert resp.status_code == 200
    assert resp.get_json() == {'status': 'ok'}


def test_documents_no_query(client):
    resp = client.get('/documents')
    assert resp.status_code == 200
    data = resp.get_json()
    assert 'documents' in data
    assert isinstance(data['documents'], list)


def test_documents_with_query(client):
    resp = client.get('/documents?q=sample')
    assert resp.status_code == 200
    data = resp.get_json()
    assert any('Sample' in d['title'] for d in data['documents'])

