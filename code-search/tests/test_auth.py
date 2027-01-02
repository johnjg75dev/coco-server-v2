from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import code_search.api as api
from code_search import auth
from code_search.config import Settings


def test_password_hash_roundtrip_and_rejection():
    stored = auth.hash_password("correct horse battery staple")
    assert stored.startswith("pbkdf2$")
    assert auth.verify_password("correct horse battery staple", stored)
    assert not auth.verify_password("wrong horse battery staple", stored)
    assert not auth.verify_password("x", "not-a-hash")


class FakeAuthDB:
    def __init__(self):
        self.users = {}
        self.settings = {}
        self.sessions = {}
        self.next_id = 1

    def count_users(self):
        return len(self.users)

    def create_user(self, username, password_hash):
        row = {
            "id": self.next_id,
            "username": username,
            "password_hash": password_hash,
            "settings": {},
            "created_at": "now",
        }
        self.next_id += 1
        self.users[username] = row
        return row

    def get_user_by_username(self, username):
        return self.users.get(username)

    def create_session(self, user_id, *, ttl_seconds):
        token = auth.new_session_token()
        self.sessions[auth.hash_session_token(token)] = user_id
        return token, "exp"

    def get_session_user(self, token):
        user_id = self.sessions.get(auth.hash_session_token(token))
        if user_id is None:
            return None
        for row in self.users.values():
            if row["id"] == user_id:
                return row
        return None

    def delete_session(self, token):
        self.sessions.pop(auth.hash_session_token(token), None)

    def get_user_settings(self, user_id):
        return self.settings.get(user_id, {})

    def set_user_settings(self, user_id, settings):
        self.settings[user_id] = dict(settings)


def make_request(db, monkeypatch, *, api_key="", headers=None, cookies=None):
    from fastapi import FastAPI

    app = FastAPI()
    app.state.settings = Settings(api_key=api_key, database_url="postgresql://unused")
    monkeypatch.setattr("code_search.api._database", lambda _: db)
    request = SimpleNamespace(
        app=app,
        headers=headers or {},
        cookies=cookies or {},
        state=SimpleNamespace(),
    )
    return request


def test_one_time_setup_creates_admin_and_locks(monkeypatch):
    db = FakeAuthDB()
    request = make_request(db, monkeypatch)

    assert api.auth_status(request)["setup_required"] is True
    result = api.auth_setup(request, api.SetupRequest(username="john", password="secret-pass-1"))
    assert result["username"] == "john"
    assert api.auth_status(request)["setup_required"] is False

    with pytest.raises(HTTPException) as excinfo:
        api.auth_setup(request, api.SetupRequest(username="mallory", password="secret-pass-2"))
    assert excinfo.value.status_code == 403


def test_setup_enforces_password_length(monkeypatch):
    db = FakeAuthDB()
    request = make_request(db, monkeypatch)
    with pytest.raises(Exception):
        api.SetupRequest(username="john", password="short")


def test_login_sets_cookie_and_me_reports_user(monkeypatch):
    from fastapi import Response

    db = FakeAuthDB()
    request = make_request(db, monkeypatch)
    api.auth_setup(request, api.SetupRequest(username="john", password="secret-pass-1"))

    response = Response()
    result = api.auth_login(request, api.LoginRequest(username="john", password="secret-pass-1"), response)
    assert result["username"] == "john"
    set_cookie = response.headers.get("set-cookie", "")
    assert "cs_session=" in set_cookie
    assert "httponly" in set_cookie.lower()

    cookie_token = set_cookie.split("cs_session=")[1].split(";")[0]
    authed_request = make_request(db, monkeypatch, cookies={"cs_session": cookie_token})
    me = api.auth_me(authed_request)
    assert me["authenticated"] is True
    assert me["username"] == "john"

    wrong = make_request(db, monkeypatch)
    with pytest.raises(HTTPException) as excinfo:
        api.auth_login(wrong, api.LoginRequest(username="john", password="nope-nope-nope"), Response())
    assert excinfo.value.status_code == 401


def test_logout_invalidates_session(monkeypatch):
    from fastapi import Response

    db = FakeAuthDB()
    request = make_request(db, monkeypatch)
    api.auth_setup(request, api.SetupRequest(username="john", password="secret-pass-1"))
    response = Response()
    api.auth_login(request, api.LoginRequest(username="john", password="secret-pass-1"), response)
    cookie_token = response.headers["set-cookie"].split("cs_session=")[1].split(";")[0]

    authed = make_request(db, monkeypatch, cookies={"cs_session": cookie_token})
    api.auth_logout(authed, Response())
    assert db.get_session_user(cookie_token) is None
    me = api.auth_me(make_request(db, monkeypatch, cookies={"cs_session": cookie_token}))
    assert me["authenticated"] is False


def test_settings_roundtrip_per_user_and_api_key_blocked(monkeypatch):
    from fastapi import Response

    db = FakeAuthDB()
    request = make_request(db, monkeypatch)
    api.auth_setup(request, api.SetupRequest(username="john", password="secret-pass-1"))
    response = Response()
    api.auth_login(request, api.LoginRequest(username="john", password="secret-pass-1"), response)
    cookie_token = response.headers["set-cookie"].split("cs_session=")[1].split(";")[0]
    authed = make_request(db, monkeypatch, cookies={"cs_session": cookie_token})
    api.authorize(authed)  # the Depends(authorize) dependency sets request.state.user

    assert api.get_settings_endpoint(authed)["settings"] == {}
    api.put_settings(
        authed,
        api.SettingsPayload(
            settings={
                "search_mode": "vector",
                "search_limit": 25,
                "jobs_auto_refresh": False,
                "jobs_refresh_seconds": 30,
                "evil_key": "ignored",
                "search_limit_typo": 9999,
            }
        ),
    )
    saved = api.get_settings_endpoint(authed)["settings"]
    assert saved == {
        "search_mode": "vector",
        "search_limit": 25,
        "jobs_auto_refresh": False,
        "jobs_refresh_seconds": 30,
    }

    api_key_request = make_request(db, monkeypatch, api_key="k3y", headers={"X-API-Key": "k3y"})
    api.authorize(api_key_request)
    assert api.get_settings_endpoint(api_key_request)["customizable"] is False
    with pytest.raises(HTTPException) as excinfo:
        api.put_settings(api_key_request, api.SettingsPayload(settings={}))
    assert excinfo.value.status_code == 403


def test_authorize_accepts_cookie_or_key_and_rejects_otherwise(monkeypatch):
    db = FakeAuthDB()
    request = make_request(db, monkeypatch, api_key="k3y")

    # no credentials at all
    with pytest.raises(HTTPException) as excinfo:
        api.authorize(request)
    assert excinfo.value.status_code == 401

    # valid API key
    keyed = make_request(db, monkeypatch, api_key="k3y", headers={"X-API-Key": "k3y"})
    api.authorize(keyed)
    assert keyed.state.user is None

    # valid cookie
    db.create_user("john", auth.hash_password("secret-pass-1"))
    token, _ = db.create_session(1, ttl_seconds=3600)
    cookie_request = make_request(db, monkeypatch, cookies={"cs_session": token})
    api.authorize(cookie_request)
    assert cookie_request.state.user["username"] == "john"

    # bogus cookie falls through to 401
    bogus = make_request(db, monkeypatch, api_key="k3y", cookies={"cs_session": "nope"})
    with pytest.raises(HTTPException):
        api.authorize(bogus)
