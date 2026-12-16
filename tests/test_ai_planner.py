"""
Fast tests for the AI planner (no browser, no network): the Claude client is
replaced by a fake that returns a fixed plan, so these run in CI without an API key.
"""
import os
import sys
import uuid
from types import SimpleNamespace

import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'backend')))

from backend import app as app_module  # noqa: E402
import ai_planner  # noqa: E402
from ai_planner import BudgetLine, ChecklistSuggestion, EventPlan, VendorPick  # noqa: E402

VENUES = [
    {'id': 1, 'name': 'אולם פאר', 'city': 'תל אביב', 'style': 'מודרני',
     'capacity': 300, 'price': 15000, 'is_open_air': False},
    {'id': 2, 'name': 'גן אירועים רויאל', 'city': 'רמת גן', 'style': 'קלאסי',
     'capacity': 120, 'price': 12000, 'is_open_air': True},
]
SUPPLIERS = [
    {'id': 7, 'name': 'DJ רועי מיקס', 'supplier_type': 'DJ', 'city': 'תל אביב', 'price': 3500},
]


def make_plan():
    return EventPlan(
        summary='חתונה בקיץ ל-200 אורחים.',
        checklist=[
            ChecklistSuggestion(title='לסגור אולם', when='שנה לפני', priority='high'),
            ChecklistSuggestion(title='להזמין צלם', when='חצי שנה לפני', priority='medium'),
            ChecklistSuggestion(title='להזמין צלם', when='חצי שנה לפני', priority='medium'),
        ],
        budget=[
            BudgetLine(category='אולם וקייטרינג', amount=60000, note='הסעיף הגדול'),
            BudgetLine(category='מוזיקה', amount=5000, note='DJ'),
        ],
        vendors=[
            VendorPick(kind='venue', id=1, reason='מכיל 300 אורחים'),
            VendorPick(kind='venue', id=999, reason='לא קיים באתר'),
            VendorPick(kind='supplier', id=7, reason='באזור המרכז'),
        ],
    )


class FakeClient:
    """Stands in for anthropic.Anthropic(): records the request and returns a plan"""

    def __init__(self, plan=None, stop_reason='end_turn'):
        self.calls = []
        response = SimpleNamespace(stop_reason=stop_reason, parsed_output=plan)
        self.beta = SimpleNamespace(messages=SimpleNamespace(parse=self._parse(response)))

    def _parse(self, response):
        def parse(**kwargs):
            self.calls.append(kwargs)
            return response
        return parse


def test_plan_is_checked_against_the_catalog():
    client = FakeClient(make_plan())
    plan = ai_planner.plan_event({'event_type': 'wedding', 'guests': 200}, 'קיץ, כשר',
                                 ['לסגור אולם'], VENUES, SUPPLIERS, client=client)

    # A task already on the checklist and a repeated task are dropped
    assert [t['title'] for t in plan['checklist']] == ['להזמין צלם']
    # A vendor id the model made up is dropped; real ones get their name from the database
    assert [(v['kind'], v['id'], v['name']) for v in plan['vendors']] == [
        ('venue', 1, 'אולם פאר'), ('supplier', 7, 'DJ רועי מיקס')]
    assert plan['budget_total'] == 65000


def test_prompt_carries_event_notes_and_catalog():
    client = FakeClient(make_plan())
    ai_planner.plan_event({'event_type': 'wedding', 'guests': 200}, 'רוצים מקום פתוח',
                          [], VENUES, SUPPLIERS, client=client)
    request = client.calls[0]
    prompt = request['messages'][0]['content']
    assert 'רוצים מקום פתוח' in prompt
    assert 'id=1' in prompt and 'id=7' in prompt
    # The venue that can hold 200 guests is listed before the one that can't
    assert prompt.index('id=1') < prompt.index('id=2')
    assert request['output_format'] is EventPlan


def test_long_notes_are_cut():
    client = FakeClient(make_plan())
    ai_planner.plan_event({}, 'א' * 5000, [], VENUES, SUPPLIERS, client=client)
    prompt = client.calls[0]['messages'][0]['content']
    assert 'א' * ai_planner.MAX_NOTES_CHARS in prompt
    assert 'א' * (ai_planner.MAX_NOTES_CHARS + 1) not in prompt


def test_declined_request_is_an_error():
    with pytest.raises(ai_planner.AIPlannerError):
        ai_planner.plan_event({}, '', [], VENUES, SUPPLIERS, client=FakeClient(None, stop_reason='refusal'))


# ---------- the endpoint ----------

@pytest.fixture
def client():
    app_module.app.config['TESTING'] = True
    with app_module.app.test_client() as test_client:
        yield test_client


def login_with_event(client):
    email = f"user-{uuid.uuid4().hex[:8]}@example.com"
    client.post('/api/register', json={'firstName': 'Test', 'lastName': 'User', 'email': email, 'password': 'abc12345'})
    client.post('/api/login', json={'email': email, 'password': 'abc12345'})
    client.post('/api/cart/add', json={'id': 1, 'type': 'Venue', 'name': 'אולם פאר', 'price': 15000})
    return client.post('/api/save_event', json={'event_type': 'wedding'}).get_json()['event_id']


def test_endpoint_returns_a_checked_plan(client, monkeypatch):
    event_id = login_with_event(client)
    fake = FakeClient(make_plan())
    real_plan_event = ai_planner.plan_event
    monkeypatch.setattr(ai_planner, 'plan_event',
                        lambda *args, **kwargs: real_plan_event(*args, client=fake, **kwargs))

    response = client.post(f'/api/event/{event_id}/ai-plan', json={'notes': 'חתונה בקיץ'})
    assert response.status_code == 200
    data = response.get_json()
    assert data['summary']
    assert any(v['id'] == 1 for v in data['vendors'])
    assert all(v['id'] != 999 for v in data['vendors'])


def test_endpoint_without_credentials_answers_503(client, monkeypatch):
    event_id = login_with_event(client)

    def unavailable(*args, **kwargs):
        raise ai_planner.AIPlannerUnavailable('no key')
    monkeypatch.setattr(ai_planner, 'plan_event', unavailable)

    assert client.post(f'/api/event/{event_id}/ai-plan', json={}).status_code == 503


def test_endpoint_rejects_another_users_event(client):
    event_id = login_with_event(client)
    client.post('/api/logout')
    login_with_event(client)
    assert client.post(f'/api/event/{event_id}/ai-plan', json={}).status_code == 403


def test_manage_page_shows_the_planner(client):
    event_id = login_with_event(client)
    page = client.get(f'/event/{event_id}/manage').get_data(as_text=True)
    assert 'id="ai-planner"' in page


def test_endpoint_needs_login(client):
    response = client.post('/api/event/1/ai-plan', json={})
    assert response.status_code in (302, 401)
