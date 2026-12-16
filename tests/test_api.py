"""
Fast API tests (no browser): run with the Flask test client against a temporary
database (see EASYEVENTS_DB_PATH in conftest.py). Part of the fast CI suite.
"""
import os
import sqlite3
import sys
import uuid

import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'backend')))

from backend import app as app_module  # noqa: E402

PASSWORD = "abc12345"


@pytest.fixture
def client():
    app_module.app.config['TESTING'] = True
    with app_module.app.test_client() as test_client:
        yield test_client


def register_and_login(client):
    """Create a new user with a unique email, log in, and return the email"""
    email = f"user-{uuid.uuid4().hex[:8]}@example.com"
    response = client.post('/api/register', json={
        'firstName': 'Test', 'lastName': 'User', 'email': email, 'password': PASSWORD,
    })
    assert response.status_code == 201
    response = client.post('/api/login', json={'email': email, 'password': PASSWORD})
    assert response.status_code == 200
    return email


def create_event(client):
    client.post('/api/cart/add', json={'id': 1, 'type': 'Venue', 'name': 'אולם פאר', 'price': 15000})
    response = client.post('/api/save_event', json={'event_type': 'wedding'})
    assert response.status_code == 201
    return response.get_json()['event_id']


def test_user_list_is_not_exposed(client):
    assert client.get('/api/users').status_code == 404


def test_stats_do_not_reveal_database_path(client):
    data = client.get('/api/stats').get_json()
    assert 'database' not in data


def test_no_demo_user_by_default(client):
    response = client.post('/api/login', json={'email': 'demo@example.com', 'password': '123456'})
    assert response.status_code != 200


def test_password_reset_flow(client):
    email = register_and_login(client)
    client.post('/api/logout')

    response = client.post('/api/forgot-password', json={'email': email})
    assert response.status_code == 200

    conn = app_module.get_db_connection()
    token = conn.execute('SELECT reset_token FROM users WHERE email = ?', (email,)).fetchone()[0]
    conn.close()
    assert token

    new_password = "newpass123"
    response = client.post(f'/api/reset-password/{token}', json={'password': new_password})
    assert response.status_code == 200

    response = client.post('/api/login', json={'email': email, 'password': new_password})
    assert response.status_code == 200


def test_add_guest_to_event(client):
    register_and_login(client)
    event_id = create_event(client)

    response = client.post(f'/api/event/{event_id}/guests', json={'name': 'דנה', 'invites_count': 3})
    assert response.status_code == 200
    assert response.get_json()['success'] is True

    guests = client.get(f'/api/event/{event_id}/guests').get_json()['guests']
    assert [(g['name'], g['invites_count']) for g in guests] == [('דנה', 3)]


def test_cannot_touch_another_users_event(client):
    register_and_login(client)
    event_id = create_event(client)
    client.post('/api/logout')

    register_and_login(client)
    response = client.post(f'/api/event/{event_id}/guests', json={'name': 'פולש'})
    assert response.status_code == 403


def test_old_database_gets_missing_columns(tmp_path, monkeypatch):
    old_db = tmp_path / "old.db"
    conn = sqlite3.connect(old_db)
    conn.execute('''CREATE TABLE users (id INTEGER PRIMARY KEY, first_name TEXT, last_name TEXT,
                    email TEXT, phone TEXT, password_hash TEXT, newsletter BOOLEAN,
                    created_at TIMESTAMP)''')
    conn.execute('''CREATE TABLE guests (id INTEGER PRIMARY KEY, event_id INTEGER, name TEXT,
                    phone TEXT, email TEXT, status TEXT, notes TEXT, created_at TIMESTAMP)''')
    conn.commit()
    conn.close()

    monkeypatch.setattr(app_module, 'DATABASE', str(old_db))
    app_module.init_db()

    conn = sqlite3.connect(old_db)
    user_columns = {row[1] for row in conn.execute('PRAGMA table_info(users)')}
    guest_columns = {row[1] for row in conn.execute('PRAGMA table_info(guests)')}
    conn.close()
    assert {'reset_token', 'reset_token_expiry'} <= user_columns
    assert 'invites_count' in guest_columns
