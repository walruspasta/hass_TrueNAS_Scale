"""Regression tests for reconnect storms and the receive() spin loop.

Scenario: the WebSocket drops (e.g. reverse proxy restarts). The coordinator
then fires ~11 calls in parallel. Previously every call ran its own connect(),
each spawning a listen task on the shared socket, which made aiohttp raise
"Concurrent call to receive() is not allowed" in a loop that never yielded or
exited, flooding the log and exhausting memory.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest

from custom_components.truenas_scale.api import (
    TrueNASConnectionError,
    TrueNASScaleClient,
)


def _make_ws():
    ws = MagicMock()
    ws.closed = False
    ws.close = AsyncMock()
    ws.send_json = AsyncMock()
    never = asyncio.get_running_loop().create_future()

    async def _receive():
        return await never

    ws.receive = AsyncMock(side_effect=_receive)
    return ws


@pytest.mark.asyncio
async def test_parallel_real_calls_while_disconnected_connect_only_once():
    session = MagicMock()
    session.ws_connect = AsyncMock(side_effect=lambda *a, **k: _make_ws())
    client = TrueNASScaleClient("nas", "key", session=session)
    client.login = AsyncMock(return_value=True)

    tasks = [asyncio.create_task(client.call(f"m{i}", timeout=0.05)) for i in range(11)]
    await asyncio.gather(*tasks, return_exceptions=True)

    assert session.ws_connect.call_count == 1
    await client.close()


@pytest.mark.asyncio
async def test_listen_loop_exits_on_receive_runtime_error():
    client = TrueNASScaleClient("nas", "key")
    ws = MagicMock()
    ws.closed = False
    ws.receive = AsyncMock(
        side_effect=RuntimeError("Concurrent call to receive() is not allowed")
    )
    client._ws = ws
    client._connected = True
    pending = asyncio.get_running_loop().create_future()
    client._pending_requests[1] = pending

    await asyncio.wait_for(client._listen_loop(), timeout=1.0)

    assert ws.receive.call_count == 1
    assert client.is_connected is False
    with pytest.raises(TrueNASConnectionError):
        pending.result()


@pytest.mark.asyncio
async def test_failed_reconnects_back_off():
    session = MagicMock()
    session.ws_connect = AsyncMock(side_effect=aiohttp.ClientError("down"))
    client = TrueNASScaleClient("nas", "key", session=session)

    with pytest.raises(TrueNASConnectionError):
        await client.connect()
    first = session.ws_connect.call_count  # one attempt per candidate path

    # Immediate retries inside the backoff window must not touch the network.
    for _ in range(20):
        with pytest.raises(TrueNASConnectionError):
            await client.call("system.info")
    assert session.ws_connect.call_count == first


@pytest.mark.asyncio
async def test_backoff_resets_after_success():
    session = MagicMock()
    session.ws_connect = AsyncMock(side_effect=aiohttp.ClientError("down"))
    client = TrueNASScaleClient("nas", "key", session=session)
    client.login = AsyncMock(return_value=True)

    with pytest.raises(TrueNASConnectionError):
        await client.connect()
    client._next_connect_attempt = 0  # backoff window elapsed
    session.ws_connect = AsyncMock(side_effect=lambda *a, **k: _make_ws())
    assert await client.connect() is True
    assert client._reconnect_delay == client.RECONNECT_DELAY_MIN
    await client.close()


@pytest.mark.asyncio
async def test_reconnect_replaces_old_listener():
    session = MagicMock()
    session.ws_connect = AsyncMock(side_effect=lambda *a, **k: _make_ws())
    client = TrueNASScaleClient("nas", "key", session=session)
    client.login = AsyncMock(return_value=True)

    await client.connect()
    old_task = client._listen_task
    old_ws = client._ws
    old_ws.closed = True  # socket dropped
    client._connected = False

    await client.connect()
    await asyncio.sleep(0)
    assert old_task.done()
    assert client._listen_task is not old_task
    assert client._ws is not old_ws
    await client.close()


@pytest.mark.asyncio
async def test_connect_to_silent_peer_times_out_and_releases_lock():
    async def hang(*a, **k):
        await asyncio.sleep(3600)

    session = MagicMock()
    session.ws_connect = AsyncMock(side_effect=hang)
    client = TrueNASScaleClient("nas", "key", session=session)
    client.CONNECT_TIMEOUT = 0.05

    with pytest.raises(TrueNASConnectionError):
        await asyncio.wait_for(client.connect(), timeout=2.0)
    assert not client._connect_lock.locked()


@pytest.mark.asyncio
async def test_connection_lost_during_login_is_not_an_auth_error():
    from custom_components.truenas_scale.api import TrueNASAPIError, TrueNASAuthError

    client = TrueNASScaleClient("nas", "key")

    async def fake_call(method, params=None, timeout=15.0):
        try:
            raise TrueNASConnectionError("WebSocket connection lost")
        except TrueNASConnectionError as inner:
            raise TrueNASAPIError(f"Error calling TrueNAS method '{method}': {inner}") from inner

    client.call = AsyncMock(side_effect=fake_call)
    with pytest.raises(TrueNASConnectionError):
        await client.login()
    with pytest.raises(TrueNASConnectionError):
        try:
            await client.login()
        except TrueNASAuthError:  # must not be classified as bad credentials
            pytest.fail("connection loss reported as auth failure")


@pytest.mark.asyncio
async def test_login_timeout_mentioning_auth_method_is_not_an_auth_error():
    from custom_components.truenas_scale.api import TrueNASAPIError, TrueNASAuthError

    client = TrueNASScaleClient("nas", "key")
    calls = []

    async def fake_call(method, params=None, timeout=15.0):
        calls.append(method)
        raise TrueNASAPIError(f"Timeout calling TrueNAS method '{method}'")

    client.call = AsyncMock(side_effect=fake_call)
    with pytest.raises(TrueNASAuthError) as exc:
        await client.login()
    # All three login variants were tried; the final generic failure is fine,
    # but the first timeout must not have short-circuited as "auth failed".
    assert calls == ["auth.login_ex", "auth.login_ex", "auth.login_with_api_key"]
    assert "provided API key" in str(exc.value)


@pytest.mark.asyncio
async def test_failed_attempt_does_not_change_configured_path():
    session = MagicMock()
    session.ws_connect = AsyncMock(side_effect=aiohttp.ClientError("down"))
    client = TrueNASScaleClient("nas", "key", session=session)

    with pytest.raises(TrueNASConnectionError):
        await client.connect()
    assert client.path == "/api/current"

    client._next_connect_attempt = 0
    session.ws_connect.reset_mock()
    with pytest.raises(TrueNASConnectionError):
        await client.connect()
    first_url = session.ws_connect.call_args_list[0].args[0]
    assert first_url.endswith("/api/current")
