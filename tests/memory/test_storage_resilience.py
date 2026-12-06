"""Optional writes and SQLite mutation contracts using only synthetic state."""

import multiprocessing as mp
import sqlite3

import pytest

import starforge.sources.memory as M
import starforge.orchestration.multiagent as MA


@pytest.fixture
def db(monkeypatch, tmp_path):
    path = tmp_path / "memory.db"
    monkeypatch.setattr(M, "DB_PATH", path)
    monkeypatch.setattr(M, "invalidate_qa_for_topic", lambda topic: None)
    return path


@pytest.mark.parametrize("with_user", [False, True])
def test_legacy_profile_migration(db, with_user):
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE user_profile (key TEXT PRIMARY KEY, value TEXT, updated_at REAL)")
        conn.execute("INSERT INTO user_profile VALUES ('interest', 'astronomy', 42)")
        if with_user:
            conn.execute("ALTER TABLE user_profile ADD COLUMN user_id TEXT DEFAULT 'starforge'")
            conn.execute("UPDATE user_profile SET user_id='legacy'")
    old_scope = 'legacy' if with_user else 'starforge'
    M.save_profile('interest', 'geology', user_id='other')
    assert M.load_profiles(old_scope) == [{'key': 'interest', 'value': 'astronomy'}]
    assert M.load_profiles('other') == [{'key': 'interest', 'value': 'geology'}]
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT updated_at FROM user_profile WHERE user_id=?", (old_scope,)).fetchone() == (42,)


def test_optional_profile_update_is_atomic_and_nonfatal(db, caplog):
    M.save_profile('existing', 'old', user_id='test')
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TRIGGER reject_field BEFORE INSERT ON user_profile
                        WHEN NEW.key = 'rejected' BEGIN SELECT RAISE(ABORT, 'synthetic failure'); END""")
    out = MA.profile_updater_node(MA.AgentState(user_id='test', profiles=[
        {'key': 'existing', 'value': 'new'}, {'key': 'rejected', 'value': 'value'},
    ]))
    assert out == {}
    assert M.load_profiles('test') == [{'key': 'existing', 'value': 'old'}]
    assert 'synthetic failure' in caplog.text


def _probe_sqlite_writer(path, pipe):
    try:
        with sqlite3.connect(path, timeout=0) as conn:
            conn.execute('BEGIN IMMEDIATE')
        pipe.send(True)
    except sqlite3.OperationalError as exc:
        pipe.send(str(exc))
    finally:
        pipe.close()


def test_memory_mutation_holds_shared_sqlite_writer(db, monkeypatch):
    """The external mutation runs under a cross-process SQLite reservation."""
    ctx = mp.get_context('spawn')
    receiver, sender = ctx.Pipe(duplex=False)

    def synthetic_write(*args, **kwargs):
        process = ctx.Process(target=_probe_sqlite_writer, args=(db, sender))
        process.start()
        try:
            assert receiver.poll(10)
            result = receiver.recv()
            assert isinstance(result, str) and 'locked' in result
        finally:
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join()
        return 1

    monkeypatch.setattr(M, '_save_research', synthetic_write)
    assert M.save_research('synthetic', 'synthetic') == 1
    assert M.memory_cache_generation() == 1


def test_source_delete_failure_is_reported(db, monkeypatch):
    M.save_topic_sources('synthetic', ['https://example.invalid/source'])
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TRIGGER reject_delete BEFORE DELETE ON topic_sources
                        BEGIN SELECT RAISE(ABORT, 'synthetic failure'); END""")

    class Client:
        def has_collection(self, name):
            return True

    calls = []
    monkeypatch.setattr(M.store, 'get_client', Client)
    monkeypatch.setattr(M.store, 'delete_by_expr', lambda *a: calls.append(a) or 1)
    with pytest.raises(sqlite3.DatabaseError, match='synthetic failure'):
        M.delete_research('synthetic')
    assert calls == []
    assert M.load_topic_sources('synthetic')[0] == ['https://example.invalid/source']


def test_source_revision_is_checked_in_write_transaction(db, monkeypatch):
    original = M._stale

    def check(conn, expected, scope):
        with sqlite3.connect(db, timeout=0) as other:
            with pytest.raises(sqlite3.OperationalError, match='locked'):
                other.execute('BEGIN IMMEDIATE')
        return original(conn, expected, scope)

    monkeypatch.setattr(M, '_stale', check)
    M.save_topic_sources('synthetic', ['https://example.invalid/source'], expected_generation=0)
    assert M.load_topic_sources('synthetic')[0] == ['https://example.invalid/source']


def test_unavailable_turn_revision_skips_optional_background_write(db, monkeypatch):
    class Agent:
        def invoke(self, payload):
            pytest.fail('background persistence requires an observed revision')

    monkeypatch.setattr(MA, 'memory_creator_agent', Agent())
    MA._memory_creator_worker({'answer': 'synthetic', 'topic': 'synthetic', 'memory_revision': -1})


def test_sqlite_commit_failure_after_remote_delete_is_reported_and_fenced(db, monkeypatch):
    M.save_topic_sources('synthetic', ['https://example.invalid/source'])
    real_connect = sqlite3.connect
    fail_commit = True

    class FailingCommit(sqlite3.Connection):
        def __exit__(self, exc_type, exc_value, traceback):
            nonlocal fail_commit
            if exc_type is None and fail_commit:
                fail_commit = False
                self.rollback()
                raise sqlite3.OperationalError('synthetic commit failure')
            return super().__exit__(exc_type, exc_value, traceback)

    class Client:
        def has_collection(self, name):
            return True

    monkeypatch.setattr(M.sqlite3, 'connect', lambda *a, **kw: real_connect(*a, **kw, factory=FailingCommit))
    monkeypatch.setattr(M.store, 'get_client', Client)
    monkeypatch.setattr(M.store, 'delete_by_expr', lambda *a: 1)
    with pytest.raises(sqlite3.OperationalError, match='synthetic commit failure'):
        M.delete_research('synthetic')
    assert M.memory_generation() == 1
    assert M.load_topic_sources('synthetic')[0] == ['https://example.invalid/source']
    assert M.delete_research('synthetic') == 1
    assert M.memory_generation() == 2
    assert M.load_topic_sources('synthetic')[0] == []
