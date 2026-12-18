"""TrueNAS Scale 25.10 / 26 JSON-RPC 2.0 over WebSocket API Client."""

import asyncio
import json
import logging
import re
import ssl
from typing import Any, Callable, Dict, List, Optional, Union

import aiohttp

_LOGGER = logging.getLogger(__name__)


def _sanitize_host_and_port(host: str, port: int) -> tuple[str, int]:
    """Clean host string to remove protocol, path, and port if embedded."""
    cleaned = host.strip()
    for prefix in ("https://", "http://", "wss://", "ws://"):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix):]
    cleaned = cleaned.split("/")[0]
    if ":" in cleaned:
        parts = cleaned.split(":")
        cleaned = parts[0]
        try:
            port = int(parts[1])
        except ValueError:
            pass
    return cleaned, port


class TrueNASAPIError(Exception):
    """General TrueNAS API error."""


class TrueNASAuthError(TrueNASAPIError):
    """Authentication error."""


class TrueNASConnectionError(TrueNASAPIError):
    """Connection error."""


def _is_connection_loss(err: BaseException) -> bool:
    """True if err (or what it wraps) means the socket went away."""
    return isinstance(err, TrueNASConnectionError) or isinstance(
        err.__cause__, TrueNASConnectionError
    )


def _looks_like_auth_rejection(err: BaseException) -> bool:
    """True if the server's error text indicates a rejected credential.

    Method names are stripped first: every wrapped error mentions
    'auth.login_ex', which previously made any failure (including a dropped
    connection) look like an authentication error.
    """
    text = re.sub(r"method '[^']*'", "method", str(err)).lower()
    return (
        ("invalid key" in text or "auth" in text or "denied" in text)
        and "-32602" not in text
        and "-32600" not in text
    )


class TrueNASScaleClient:
    """Async WebSocket client for TrueNAS Scale 25.10 / 26 JSON-RPC 2.0 API."""

    # Reconnect backoff after a failed connect(): 5 s doubling up to 5 min.
    RECONNECT_DELAY_MIN = 5.0
    RECONNECT_DELAY_MAX = 300.0
    # Hard limit for opening the socket. aiohttp's ws_connect(timeout=...) only
    # bounds the close handshake, so without this a silent peer (e.g. a proxy
    # VM mid-boot) can hold the connect lock for the session's 5-minute default.
    CONNECT_TIMEOUT = 10.0

    def __init__(
        self,
        host: str,
        api_key: str,
        username: str = "root",
        port: int = 443,
        use_ssl: bool = True,
        verify_ssl: bool = False,
        path: str = "/api/current",
        session: Optional[aiohttp.ClientSession] = None,
    ) -> None:
        clean_host, clean_port = _sanitize_host_and_port(host, port)
        self.host = clean_host
        self.api_key = api_key
        self.username = username or "root"
        self.port = clean_port
        self.use_ssl = use_ssl
        self.verify_ssl = verify_ssl
        self.path = path
        self._configured_path = path
        self._session = session
        self._own_session = False
        self._ws: Optional[aiohttp.ClientWebSocketResponse] = None
        self._req_id = 1
        self._pending_requests: Dict[Union[int, str], asyncio.Future] = {}
        self._listen_task: Optional[asyncio.Task] = None
        self._event_callbacks: List[Callable[[Dict[str, Any]], None]] = []
        self._realtime_data: Dict[str, Any] = {}
        self._connected = False
        self._connect_lock = asyncio.Lock()
        self._reconnect_delay = self.RECONNECT_DELAY_MIN
        self._next_connect_attempt = 0.0

    @property
    def is_connected(self) -> bool:
        """Return True if currently connected to the TrueNAS WebSocket API."""
        return self._connected

    def _url_for(self, path: str) -> str:
        """Construct the WebSocket URL for a given endpoint path."""
        protocol = "wss" if self.use_ssl else "ws"
        endpoint_path = path if path.startswith("/") else f"/{path}"
        return f"{protocol}://{self.host}:{self.port}{endpoint_path}"

    @property
    def ws_url(self) -> str:
        """Construct WebSocket URL for the current path."""
        return self._url_for(self.path)

    async def connect(self) -> bool:
        """Connect to TrueNAS WebSocket endpoint and authenticate.

        Serialized with a lock so parallel callers share one reconnect, and
        rate-limited with exponential backoff after failures.
        """
        async with self._connect_lock:
            if self._connected and self._ws is not None and not self._ws.closed:
                return True

            loop = asyncio.get_running_loop()
            wait = self._next_connect_attempt - loop.time()
            if wait > 0:
                raise TrueNASConnectionError(
                    f"Reconnect to TrueNAS delayed, next attempt in {wait:.0f}s"
                )

            await self._teardown_connection()
            try:
                result = await self._connect_unlocked()
            except Exception:
                self._next_connect_attempt = loop.time() + self._reconnect_delay
                _LOGGER.warning(
                    "Connection to TrueNAS at %s failed; retrying in %.0fs",
                    self.host,
                    self._reconnect_delay,
                )
                self._reconnect_delay = min(
                    self._reconnect_delay * 2, self.RECONNECT_DELAY_MAX
                )
                raise
            self._reconnect_delay = self.RECONNECT_DELAY_MIN
            self._next_connect_attempt = 0.0
            return result

    async def _teardown_connection(self) -> None:
        """Stop the current listener and close its socket, waiting for both."""
        self._connected = False
        task, self._listen_task = self._listen_task, None
        if task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        ws, self._ws = self._ws, None
        if ws is not None and not ws.closed:
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass

    async def _connect_unlocked(self) -> bool:
        """Open the socket and log in. Caller must hold _connect_lock."""
        if self._session is None:
            self._session = aiohttp.ClientSession()
            self._own_session = True

        ssl_context = None
        if self.use_ssl:
            loop = asyncio.get_running_loop()

            def _create_ssl_context() -> ssl.SSLContext:
                ctx = ssl.create_default_context()
                if not self.verify_ssl:
                    ctx.check_hostname = False
                    ctx.verify_mode = ssl.CERT_NONE
                return ctx

            ssl_context = await loop.run_in_executor(None, _create_ssl_context)

        # Candidate WebSocket paths to attempt
        # Always start from the configured path; a failed attempt must not
        # leave a fallback path (e.g. legacy /websocket) as the new default.
        candidate_paths = [self._configured_path, "/api/current", "/api/v2.0", "/websocket"]
        unique_paths = []
        for p in candidate_paths:
            if p not in unique_paths:
                unique_paths.append(p)

        last_err = None
        for p in unique_paths:
            url = self._url_for(p)
            _LOGGER.debug("Attempting WebSocket connection to %s", url)
            try:
                async with asyncio.timeout(self.CONNECT_TIMEOUT):
                    self._ws = await self._session.ws_connect(
                        url,
                        ssl=ssl_context if self.use_ssl else False,
                        autoping=True,
                        heartbeat=30.0,
                        timeout=5.0,
                    )
                self.path = p
                self._connected = True
                self._listen_task = asyncio.create_task(self._listen_loop(self._ws))

                # Perform login
                await self.login()
                _LOGGER.info("Connected and authenticated to TrueNAS Scale at %s", url)
                return True
            except TrueNASAuthError as err:
                await self._teardown_connection()
                self._fail_pending_requests(TrueNASConnectionError("Authentication failed"))
                _LOGGER.warning("Authentication failed on %s: %s", url, err)
                raise
            except Exception as err:
                self._fail_pending_requests(
                    TrueNASConnectionError(f"Connection failed: {err}")
                )
                await self._teardown_connection()
                last_err = err
                if isinstance(err, TimeoutError):
                    # Host not answering: other paths on it won't either.
                    _LOGGER.debug("Timed out connecting to %s; skipping other paths", url)
                    break
                _LOGGER.debug("Failed connecting to %s: %s", url, err)

        reason = (
            f"no response within {self.CONNECT_TIMEOUT:.0f}s"
            if isinstance(last_err, TimeoutError)
            else str(last_err)
        )
        raise TrueNASConnectionError(f"Could not connect to TrueNAS Scale on any path: {reason}") from last_err

    async def close(self) -> None:
        """Close WebSocket connection."""
        self._fail_pending_requests(TrueNASConnectionError("Connection closed by client"))
        await self._teardown_connection()
        if self._own_session and self._session:
            await self._session.close()

    async def login(self) -> bool:
        """Authenticate using API Key via JSON-RPC 2.0 (auth.login_ex or auth.login_with_api_key)."""
        authenticated = False
        # 1. Primary method: auth.login_ex with API_KEY_PLAIN and username (TrueNAS 25.10+ standard)
        try:
            res = await self.call(
                "auth.login_ex",
                [{"mechanism": "API_KEY_PLAIN", "username": self.username, "api_key": self.api_key}],
                timeout=5.0,
            )
            if res is True or (isinstance(res, dict) and res.get("response_type") in ("SUCCESS", "CONNECTED")):
                _LOGGER.info("Successfully authenticated using auth.login_ex (with username)")
                authenticated = True
            elif isinstance(res, dict) and res.get("response_type") == "FAILED":
                raise TrueNASAuthError(f"Authentication failed: {res.get('error', 'Invalid API Key')}")
        except TrueNASAuthError:
            raise
        except Exception as err:
            _LOGGER.debug("auth.login_ex (with username) failed, trying variants: %s", err)
            if _is_connection_loss(err):
                raise TrueNASConnectionError(f"Connection lost during login: {err}") from err
            if _looks_like_auth_rejection(err):
                raise TrueNASAuthError(f"Authentication failed: {err}") from err

        if not authenticated:
            # 2. Try auth.login_ex with API_KEY_PLAIN without username
            try:
                res = await self.call(
                    "auth.login_ex",
                    [{"mechanism": "API_KEY_PLAIN", "api_key": self.api_key}],
                    timeout=5.0,
                )
                if res is True or (isinstance(res, dict) and res.get("response_type") in ("SUCCESS", "CONNECTED")):
                    _LOGGER.info("Successfully authenticated using auth.login_ex (without username)")
                    authenticated = True
                elif isinstance(res, dict) and res.get("response_type") == "FAILED":
                    raise TrueNASAuthError(f"Authentication failed: {res.get('error', 'Invalid API Key')}")
            except TrueNASAuthError:
                raise
            except Exception as err:
                _LOGGER.debug("auth.login_ex (without username) failed, trying fallback: %s", err)
                if _is_connection_loss(err):
                    raise TrueNASConnectionError(f"Connection lost during login: {err}") from err
                if _looks_like_auth_rejection(err):
                    raise TrueNASAuthError(f"Authentication failed: {err}") from err

        if not authenticated:
            # 3. Fallback method: auth.login_with_api_key (for TrueNAS versions < 25.10)
            try:
                res = await self.call("auth.login_with_api_key", [self.api_key], timeout=5.0)
                if res is True or (isinstance(res, dict) and res.get("response_type") in ("SUCCESS", "CONNECTED")):
                    _LOGGER.info("Authenticated using auth.login_with_api_key fallback")
                    authenticated = True
                elif isinstance(res, dict) and res.get("response_type") == "FAILED":
                    raise TrueNASAuthError(f"Authentication failed: {res.get('error', 'Invalid API Key')}")
            except TrueNASAuthError:
                raise
            except Exception as err:
                _LOGGER.debug("auth.login_with_api_key failed: %s", err)
                if _is_connection_loss(err):
                    raise TrueNASConnectionError(f"Connection lost during login: {err}") from err

        if not authenticated:
            raise TrueNASAuthError("Authentication failed with provided API key")

        # Subscribe to real-time events upon successful login
        for sub_topic in ("reporting.realtime", "reporting.realtime:{}", 'reporting.realtime:{"interval": 2}'):
            try:
                await self.call("core.subscribe", [sub_topic], timeout=5.0)
                _LOGGER.info("Subscribed to %s", sub_topic)
            except Exception as err:
                _LOGGER.debug("Could not subscribe to %s: %s", sub_topic, err)

        return True

    async def call(
        self,
        method: str,
        params: Optional[Union[List[Any], Dict[str, Any]]] = None,
        timeout: float = 15.0,
    ) -> Any:
        """Execute a JSON-RPC 2.0 method call."""
        if not self._connected or not self._ws or self._ws.closed:
            if method.startswith("auth."):
                raise TrueNASConnectionError("Not connected to WebSocket during authentication")
            await self.connect()

        req_id = self._req_id
        self._req_id += 1

        payload: Dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
        }
        if isinstance(params, list):
            payload["params"] = params
        elif isinstance(params, dict):
            payload["params"] = [params]
        else:
            payload["params"] = []

        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self._pending_requests[req_id] = future

        try:
            await self._ws.send_json(payload)
            result = await asyncio.wait_for(future, timeout=timeout)
            return result
        except asyncio.TimeoutError:
            self._pending_requests.pop(req_id, None)
            raise TrueNASAPIError(f"Timeout calling TrueNAS method '{method}'")
        except Exception as err:
            self._pending_requests.pop(req_id, None)
            raise TrueNASAPIError(f"Error calling TrueNAS method '{method}': {err}") from err

    async def subscribe(self, collection: str = "*") -> Any:
        """Subscribe to real-time events."""
        return await self.call("core.subscribe", [collection])

    async def _listen_loop(
        self, ws: Optional[aiohttp.ClientWebSocketResponse] = None
    ) -> None:
        """Background loop reading messages from one specific WebSocket.

        Exits when that socket closes, errors, or is replaced; never retries
        receive() in place, so a broken socket cannot become a hot loop.
        """
        if ws is None:
            ws = self._ws
        while ws is not None and not ws.closed and self._ws is ws:
            try:
                msg = await ws.receive()
            except asyncio.CancelledError:
                break
            except Exception as err:  # noqa: BLE001
                _LOGGER.warning("TrueNAS WebSocket receive failed, disconnecting: %s", err)
                self._mark_lost(ws, "WebSocket receive failed")
                break

            if msg.type == aiohttp.WSMsgType.TEXT:
                try:
                    self._handle_message(json.loads(msg.data))
                except Exception as err:  # noqa: BLE001
                    _LOGGER.error("Error handling TrueNAS WebSocket message: %s", err)
            elif msg.type in (
                aiohttp.WSMsgType.CLOSE,
                aiohttp.WSMsgType.CLOSING,
                aiohttp.WSMsgType.CLOSED,
                aiohttp.WSMsgType.ERROR,
            ):
                _LOGGER.warning("TrueNAS WebSocket connection closed or encountered an error")
                self._mark_lost(ws, "WebSocket connection lost")
                break

    def _mark_lost(self, ws: aiohttp.ClientWebSocketResponse, reason: str) -> None:
        """Mark the connection down if ws is still the active socket."""
        if self._ws is ws:
            self._connected = False
            self._fail_pending_requests(TrueNASConnectionError(reason))

    def _fail_pending_requests(self, exc: Exception) -> None:
        """Reject all pending requests with an exception."""
        pending = list(self._pending_requests.items())
        self._pending_requests.clear()
        for _, future in pending:
            if not future.done():
                future.set_exception(exc)

    def _handle_message(self, data: Dict[str, Any]) -> None:
        """Process incoming WebSocket JSON-RPC message or notification."""
        raw_id = data.get("id")
        if raw_id is not None:
            matched_key = None
            if raw_id in self._pending_requests:
                matched_key = raw_id
            elif isinstance(raw_id, str) and raw_id.isdigit() and int(raw_id) in self._pending_requests:
                matched_key = int(raw_id)
            elif isinstance(raw_id, int) and str(raw_id) in self._pending_requests:
                matched_key = str(raw_id)

            if matched_key is not None:
                future = self._pending_requests.pop(matched_key)
                if not future.done():
                    if "error" in data:
                        err_info = data["error"]
                        err_msg = err_info.get("message") if isinstance(err_info, dict) else str(err_info)
                        err_code = err_info.get("code") if isinstance(err_info, dict) else "N/A"
                        future.set_exception(
                            TrueNASAPIError(
                                f"JSON-RPC Error {err_code}: {err_msg}"
                            )
                        )
                    else:
                        future.set_result(data.get("result"))
                return

        # Catch all notifications & realtime telemetry updates
        msg_type = str(data.get("method") or data.get("collection") or data.get("msg") or "")
        params = data.get("params")
        if isinstance(params, list) and len(params) > 0:
            params = params[0]
        if not isinstance(params, dict):
            params = data.get("fields") if isinstance(data.get("fields"), dict) else data

        collection = str(params.get("collection") or params.get("name") or "") if isinstance(params, dict) else ""

        is_realtime = (
            "reporting.realtime" in msg_type
            or "reporting.realtime" in collection
        )

        if is_realtime:
            fields = params.get("fields") if isinstance(params, dict) and isinstance(params.get("fields"), dict) else params
            if isinstance(fields, dict):
                self._realtime_data.update(fields)
                _LOGGER.debug("Realtime telemetry updated: %s", list(fields.keys()))

        for callback in self._event_callbacks:
            try:
                callback(data if isinstance(data, dict) else {})
            except Exception as err:
                _LOGGER.error("Error in event callback: %s", err)

    def register_callback(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """Register a callback for collection_update events."""
        self._event_callbacks.append(callback)

    async def async_get_realtime_cache(self) -> Dict[str, Any]:
        """Fetch cached realtime statistics."""
        return dict(self._realtime_data)

    async def async_get_interfaces(self) -> List[Dict[str, Any]]:
        """Fetch network interfaces."""
        return await self.call("interface.query")

    async def async_get_system_info(self) -> Dict[str, Any]:
        """Fetch system information."""
        return await self.call("system.info")

    async def async_get_pools(self) -> List[Dict[str, Any]]:
        """Fetch ZFS pool information."""
        return await self.call("pool.query")

    async def async_get_datasets(self) -> List[Dict[str, Any]]:
        """Fetch datasets information."""
        try:
            return await self.call("pool.dataset.query")
        except Exception:
            return await self.call("dataset.query")

    async def async_get_disks(self) -> List[Dict[str, Any]]:
        """Fetch disk information."""
        return await self.call("disk.query")

    async def async_get_disk_temperatures(self) -> Dict[str, Any]:
        """Fetch disk temperatures."""
        return await self.call("disk.temperatures")

    async def async_get_services(self) -> List[Dict[str, Any]]:
        """Fetch system services."""
        return await self.call("service.query")

    async def async_get_apps(self) -> List[Dict[str, Any]]:
        """Fetch installed applications/containers."""
        return await self.call("app.query")

    async def async_get_alerts(self) -> List[Dict[str, Any]]:
        """Fetch active system alerts."""
        return await self.call("alert.list")

    async def async_get_vms(self) -> List[Dict[str, Any]]:
        """Fetch Virtual Machines."""
        return await self.call("vm.query")

    async def async_upgrade_app(self, app_name: str) -> Any:
        """Upgrade an application to the latest version."""
        try:
            return await self.call("app.upgrade", {"app_name": app_name})
        except Exception:
            try:
                return await self.call("app.upgrade", [app_name])
            except Exception:
                try:
                    return await self.call("chart.release.upgrade", {"release_name": app_name})
                except Exception:
                    return await self.call("chart.release.upgrade", [app_name])

