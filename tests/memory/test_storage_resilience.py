"""Optional writes and SQLite mutation contracts using only synthetic state."""

import multiprocessing as mp
import sqlite3
import subprocess
import sys
from contextlib import closing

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
    assert M.load_profiles(old_scope) == [{'key': 'interest', 'value': 'astronomy'}]
    assert M.load_profiles('other') == []
    with closing(sqlite3.connect(db)) as conn:
        assert [row[1] for row in conn.execute('PRAGMA table_info(user_profile)') if row[5]] == ['key']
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
    MA._persist_profile([('existing', 'new'), ('rejected', 'value')], 'test', ('request', 'thread'), 0)
    assert M.load_profiles('test') == [{'key': 'existing', 'value': 'old'}]
    assert 'synthetic failure' in caplog.text


def test_profile_reader_on_missing_file_does_not_create_database(db):
    assert M.load_profiles('test') == []
    assert M.profile_generation('test') == 0
    assert not db.exists()


def test_direct_profile_prompt_degrades_on_exclusive_sqlite_lock(db, caplog):
    M.save_profile('interest', 'astronomy', 'test')
    with closing(sqlite3.connect(db)) as writer:
        writer.execute('BEGIN EXCLUSIVE')
        assert MA._profile_context({'user_id': 'test'}) == ''
    assert 'database is locked' in caplog.text
    assert 'astronomy' in MA._profile_context({'user_id': 'test'})


def _save_profiles_after_lock_conflict(path, channel):
    M.DB_PATH = path
    observed = M.profile_generation('waiting')
    real_connect = sqlite3.connect

    class WaitForDelete(sqlite3.Connection):
        def execute(self, sql, *args):
            if sql == 'BEGIN IMMEDIATE':
                super().execute('PRAGMA busy_timeout=0')
                try:
                    super().execute(sql)
                except sqlite3.OperationalError as exc:
                    if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                        raise
                    channel.send('busy')
                    assert channel.poll(10) and channel.recv() == 'deleted'
                else:
                    raise AssertionError('profile writer did not meet the independent SQLite lock')
            return super().execute(sql, *args)

    sqlite3.connect = lambda *a, **kw: real_connect(*a, **kw, factory=WaitForDelete)
    try:
        M.save_profiles([('interest', 'stale'), ('extra', 'stale')], 'waiting', expected_revision=observed)
        channel.send('done')
    finally:
        channel.close()


def test_profile_delete_fences_another_process_already_waiting_for_sqlite(db):
    M.save_profile('interest', 'old', 'waiting')
    M.save_profile('interest', 'other scope', 'other')
    ctx = mp.get_context('spawn')
    parent, child = ctx.Pipe()
    with parent, child, closing(sqlite3.connect(db)) as external_writer:
        external_writer.execute('BEGIN IMMEDIATE')
        process = ctx.Process(target=_save_profiles_after_lock_conflict, args=(db, child))
        process.start()
        try:
            assert parent.poll(25) and parent.recv() == 'busy'
            external_writer.rollback()
            assert M.delete_profile('interest', 'waiting') == 1
            parent.send('deleted')
            assert parent.poll(10) and parent.recv() == 'done'
            assert M.load_profiles('waiting') == []
            assert M.load_profiles('other') == [{'key': 'interest', 'value': 'other scope'}]
        finally:
            process.join(5)
            if process.is_alive():
                process.terminate()
                process.join()


def test_profile_delete_of_absent_key_fences_pending_write_only_in_its_scope(db):
    expected = M.profile_generation('target')
    other = M.profile_generation('other')
    assert M.delete_profile('interest', 'target') == 0
    M.save_profiles([('interest', 'stale')], 'target', expected_revision=expected)
    M.save_profiles([('interest', 'unaffected')], 'other', expected_revision=other)
    assert M.load_profiles('target') == []
    assert M.load_profiles('other') == [{'key': 'interest', 'value': 'unaffected'}]


def test_memory_mutation_holds_shared_sqlite_writer(db, monkeypatch):
    """The external mutation runs under a cross-process SQLite reservation."""
    def synthetic_write(*args, **kwargs):
        probe = subprocess.run([sys.executable, '-c', """
import sqlite3, sys
try:
    with sqlite3.connect(sys.argv[1], timeout=0) as conn:
        conn.execute('BEGIN IMMEDIATE')
except sqlite3.OperationalError as exc:
    print(exc)
""", str(db)], check=True, timeout=10, capture_output=True, text=True)
        assert 'locked' in probe.stdout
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


def _save_before_delete_compensation(db, marker, sender):
    M.DB_PATH = db

    def save(*args):
        marker.write_text('old memory')
        return 1

    M._save_research = save
    M.invalidate_qa_for_topic = lambda topic: None
    try:
        sender.send(M.save_research('synthetic', 'old memory', expected_generation=0,
                                    sources=['https://example.invalid/late']))
    finally:
        sender.close()


def test_sqlite_commit_failure_requires_delete_retry_after_interleaved_write(db, monkeypatch):
    M.save_topic_sources('synthetic', ['https://example.invalid/source'])
    marker = db.with_suffix('.synthetic-vector-state')
    marker.write_text('initial memory')
    observed_deletes = []
    real_connect = sqlite3.connect
    fail_commit = True

    class FailingCommit(sqlite3.Connection):
        def commit(self):
            nonlocal fail_commit
            if fail_commit:
                fail_commit = False
                raise sqlite3.OperationalError('synthetic commit failure')
            return super().commit()

    class Client:
        def has_collection(self, name):
            return True

    def delete(*args):
        observed_deletes.append(marker.read_text())
        marker.unlink()
        return 1

    compensate = M._recover_generation

    def interleave_then_compensate(scope):
        assert not marker.exists()
        ctx = mp.get_context('spawn')
        receiver, sender = ctx.Pipe(duplex=False)
        with receiver, sender:
            worker = ctx.Process(target=_save_before_delete_compensation, args=(db, marker, sender))
            worker.start()
            try:
                assert receiver.poll(20)
                assert receiver.recv() == 1
            finally:
                worker.join(5)
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
        compensate(scope)

    monkeypatch.setattr(M.sqlite3, 'connect', lambda *a, **kw: real_connect(*a, **kw, factory=FailingCommit))
    monkeypatch.setattr(M.store, 'get_client', Client)
    monkeypatch.setattr(M.store, 'delete_by_expr', delete)
    monkeypatch.setattr(M, '_recover_generation', interleave_then_compensate)
    with pytest.raises(sqlite3.OperationalError, match='synthetic commit failure'):
        M.delete_research('synthetic')
    assert M.memory_generation() == 1
    assert marker.read_text() == 'old memory'
    assert M.load_topic_sources('synthetic')[0] == ['https://example.invalid/source', 'https://example.invalid/late']
    assert M.delete_research('synthetic') == 1
    assert M.memory_generation() == 2
    assert observed_deletes == ['initial memory', 'old memory']
    assert not marker.exists()
    assert M.load_topic_sources('synthetic')[0] == []


def test_busy_commit_retries_without_releasing_writer_or_repeating_delete(db, monkeypatch):
    M.save_topic_sources('synthetic', ['https://example.invalid/source'])
    real_connect = sqlite3.connect
    commits = 0

    class BusyCommit(sqlite3.Connection):
        def commit(self):
            nonlocal commits
            commits += 1
            if commits == 1:
                exc = sqlite3.OperationalError('synthetic SQLITE_BUSY')
                exc.sqlite_errorcode = sqlite3.SQLITE_BUSY
                raise exc
            with real_connect(db, timeout=0) as competing:
                with pytest.raises(sqlite3.OperationalError, match='locked'):
                    competing.execute('BEGIN IMMEDIATE')
            return super().commit()

    class Client:
        def has_collection(self, name):
            return True

    deletes = []
    monkeypatch.setattr(M.sqlite3, 'connect', lambda *a, **kw: real_connect(*a, **kw, factory=BusyCommit))
    monkeypatch.setattr(M.store, 'get_client', Client)
    monkeypatch.setattr(M.store, 'delete_by_expr', lambda *a: deletes.append(a) or 1)
    assert M.delete_research('synthetic') == 1
    assert len(deletes) == 1
    assert M.memory_generation() == 1
    assert M.load_topic_sources('synthetic')[0] == []
