"""用户画像删除与后台回写的隔离回归。"""

import asyncio

import pytest

from starforge.sources import memory as M
from starforge.orchestration import multiagent as MA


@pytest.fixture(autouse=True)
def profile_db(monkeypatch, tmp_path):
    monkeypatch.setattr(M, "DB_PATH", tmp_path / "profiles.db")
    monkeypatch.setattr(MA, "_MEMORY_PERSIST", True)


def test_deleted_profile_cannot_be_restored_by_old_task():
    M.save_profile("家乡", "武汉", user_id="a")
    revision = M.profile_generation("a")
    assert M.delete_profile("家乡", user_id="a") == 1
    assert M.profile_generation("a") == revision + 1
    assert M.save_profile("家乡", "武汉", user_id="a", expected_revision=revision) is False
    assert M.load_profiles("a") == []


def test_delete_missing_key_also_rejects_in_flight_first_write():
    revision = M.profile_generation("a")
    assert M.delete_profile("家乡", user_id="a") == 0
    assert M.save_profile("家乡", "武汉", user_id="a", expected_revision=revision) is False
    assert M.load_profiles("a") == []


def test_new_turn_can_save_information_again():
    M.save_profile("家乡", "武汉", user_id="a")
    M.delete_profile("家乡", user_id="a")
    revision = M.profile_generation("a")
    assert M.save_profile("家乡", "上海", user_id="a", expected_revision=revision) is True
    assert M.load_profiles("a") == [{"key": "家乡", "value": "上海"}]


def test_profile_revision_is_isolated_by_user():
    M.save_profile("兴趣", "摄影", user_id="b")
    revision = M.profile_generation("b")
    M.delete_profile("家乡", user_id="a")
    assert M.profile_generation("b") == revision
    assert M.save_profile("兴趣", "天文", user_id="b", expected_revision=revision) is True
    assert M.load_profiles("b") == [{"key": "兴趣", "value": "天文"}]


def test_profile_delete_does_not_invalidate_knowledge_version():
    revision = M.memory_generation()
    M.delete_profile("家乡", user_id="a")
    assert M.memory_generation() == revision


def test_begin_turn_captures_latest_profile_revision():
    M.delete_profile("家乡", user_id="a")
    values = MA.begin_turn_node(MA.AgentState(user_id="a", profile_revision=100))
    assert values["profile_revision"] == M.profile_generation("a") == 1


def test_unavailable_profile_version_does_not_abort_answer(monkeypatch):
    def unavailable(_):
        raise RuntimeError("SQLite unavailable")
    monkeypatch.setattr(MA, "profile_generation", unavailable)
    values = MA.begin_turn_node(MA.AgentState(user_id="a"))
    assert values["profile_revision"] == -1
    monkeypatch.setattr(MA, "save_profile", lambda *a, **kw: pytest.fail("不能无版本写入"))
    MA.profile_updater_node(MA.AgentState(user_id="a", profile_revision=-1,
                                        profiles=[{"key": "家乡", "value": "武汉"}]))


def test_profile_updater_passes_captured_revision_to_atomic_write():
    values = MA.begin_turn_node(MA.AgentState(user_id="a"))
    M.delete_profile("家乡", user_id="a")
    state = MA.AgentState(user_id="a", profile_revision=values["profile_revision"],
                          profiles=[{"key": "家乡", "value": "武汉"}])
    MA.profile_updater_node(state)
    assert M.load_profiles("a") == []


def test_delayed_postprocess_cannot_resurrect_deleted_profile(monkeypatch):
    monkeypatch.setattr(MA, "_postprocess_gate", asyncio.Semaphore(1))
    M.save_profile("家乡", "武汉", user_id="a")
    revision = MA.begin_turn_node(MA.AgentState(user_id="a"))["profile_revision"]

    async def run():
        started = asyncio.Event()
        resume = asyncio.Event()
        async def decision(_):
            started.set()
            await resume.wait()
            return {"save_type": "skip", "profiles": [{"key": "家乡", "value": "武汉"}]}
        monkeypatch.setattr(MA, "memory_postprocess_node", decision)
        task = asyncio.create_task(MA._postprocess(MA.AgentState(user_id="a", profile_revision=revision)))
        try:
            await asyncio.wait_for(started.wait(), 1)
            await asyncio.to_thread(M.delete_profile, "家乡", user_id="a")
            resume.set()
            await asyncio.wait_for(task, 1)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(run())
    assert M.load_profiles("a") == []


def test_memory_and_profile_access_close_their_connections(monkeypatch):
    connections = []
    original_connect = M.sqlite3.connect
    class Connection(M.sqlite3.Connection):
        closed = False
        def close(self):
            self.closed = True
            super().close()
    def connect(*args, **kwargs):
        conn = original_connect(*args, **kwargs, factory=Connection)
        connections.append(conn)
        return conn
    monkeypatch.setattr(M.sqlite3, "connect", connect)
    M.memory_generation()
    M._advance_generation()
    M.profile_generation("a")
    M.save_profile("兴趣", "天文", user_id="a")
    M.load_profiles("a")
    M.delete_profile("兴趣", user_id="a")
    assert connections and all(conn.closed for conn in connections)


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
@pytest.mark.parametrize("repeat", range(5))
def test_repeated_deletions_increment_without_lost_updates(warm, repeat):
    from concurrent.futures import ThreadPoolExecutor
    import threading

    if warm:
        assert M.profile_generation("a") == 0
    barrier = threading.Barrier(4)
    def delete(_):
        barrier.wait(timeout=5)
        return M.delete_profile("家乡", user_id="a")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(delete, range(8)))
    assert results == [0] * 8
    assert M.profile_generation("a") == 8


def test_warm_connections_do_not_repeat_schema_writes(monkeypatch):
    queries = []
    original_connect = M.sqlite3.connect
    def connect(*args, **kwargs):
        conn = original_connect(*args, **kwargs)
        conn.set_trace_callback(queries.append)
        return conn
    monkeypatch.setattr(M.sqlite3, "connect", connect)
    M.profile_generation("a")
    assert sum("CREATE TABLE IF NOT EXISTS user_profile" in q for q in queries) == 1
    queries.clear()
    M.profile_generation("a")
    M.save_profile("家乡", "武汉", user_id="a")
    M.load_profiles("a")
    M.delete_profile("家乡", user_id="a")
    assert not any(q.lstrip().upper().startswith(("CREATE", "ALTER")) for q in queries)


def test_old_profile_schema_migrates_without_losing_values():
    from contextlib import closing
    with closing(M.sqlite3.connect(str(M.DB_PATH))) as conn, conn:
        conn.execute("CREATE TABLE user_profile (key TEXT PRIMARY KEY, value TEXT, updated_at REAL)")
        conn.execute("INSERT INTO user_profile VALUES ('家乡', '武汉', 0)")
    assert M.profile_generation() == 0
    assert M.load_profiles() == [{"key": "家乡", "value": "武汉"}]
    with closing(M.sqlite3.connect(str(M.DB_PATH))) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == M._PROFILE_SCHEMA_VERSION


def test_initialization_failure_rolls_back_and_closes_connection(monkeypatch):
    original_connect = M.sqlite3.connect
    connections = []
    failure = [True]
    class Connection(M.sqlite3.Connection):
        closed = False
        def execute(self, sql, *args, **kwargs):
            if failure[0] and "CREATE TABLE IF NOT EXISTS profile_revision" in sql:
                failure[0] = False
                raise M.sqlite3.OperationalError("simulated schema failure")
            return super().execute(sql, *args, **kwargs)
        def close(self):
            self.closed = True
            super().close()
    def connect(*args, **kwargs):
        conn = original_connect(*args, **kwargs, factory=Connection)
        connections.append(conn)
        return conn
    monkeypatch.setattr(M.sqlite3, "connect", connect)
    with pytest.raises(M.sqlite3.OperationalError, match="simulated schema failure"):
        M.profile_generation("a")
    assert connections[0].closed
    with original_connect(str(M.DB_PATH)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
        assert conn.execute("SELECT name FROM sqlite_master WHERE name = 'user_profile'").fetchone() is None
    conn.close()
    assert M.profile_generation("a") == 0
    assert all(connection.closed for connection in connections)


def test_recreated_database_at_same_path_is_initialized_again():
    M.save_profile("家乡", "武汉", user_id="a")
    M.DB_PATH.unlink()
    assert M.profile_generation("a") == 0
    assert M.load_profiles("a") == []
