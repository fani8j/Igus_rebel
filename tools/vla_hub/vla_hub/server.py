"""vla_hub web server: Tornado on 127.0.0.1 only (same token scheme as src/dual_cut_ui).

* ``/`` and ``/static/*`` carry no data and are public; every ``/api/*`` request needs the per-run token in ``X-Token``
  (plus a local Host header; a POST also a local Origin).
* ``/media/*`` (video, images, quality report) needs the HttpOnly SameSite=Strict cookie that ``POST /api/session`` sets
  (a ``<video>`` tag cannot send headers) plus the Host check.  Files come only from ``Catalog.resolve_media`` or the quality
  resolver of actions.py; large files are streamed in chunks with HTTP Range support, never read whole into memory.
* Everything that touches the (USB) disk runs in thread pools, never on the IOLoop.  ``Context.stop_pool`` is reserved for the
  robot software stop; ``Context.robot`` is built on first use.
* Page ids are issued here (``POST /api/robot/page``); an ``X-Page-Id`` this server did not issue counts as "no page id".  A 0.5 s
  ``PeriodicCallback`` (``WATCHDOG_MS``) runs ``RobotApi.watchdog_tick`` on its own pool: it stops a REAL job whose controlling page
  stopped polling for more than 5 s.
"""
import asyncio
import functools
import json
import logging
import mimetypes
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional, Tuple

import tornado.ioloop
import tornado.iostream
import tornado.web

from .actions import Actions, RerunViewer, display_available, quality_summary, resolve_quality
from .auth import COOKIE_NAME, Auth
from .catalog import Catalog, MediaError, NotFound
from .rec_video import ConversionTimeout, RecVideo
from .jobs import JobRegistry
from .model_server import ModelServer
from .robot_api import PageRegistry, RobotApi, page_id_ok
from .store import SidecarError
from .util import jsonable

LOG = logging.getLogger("vla_hub")
SHUTDOWN_BUDGET_S = 40.0           # the robot step may have to stop a stack (SIGINT grace 15 s); a normal exit takes < 1 s
CHUNK = 256 * 1024
CUT_URL_RE = re.compile(r"^http://(127\.0\.0\.1|localhost):\d{1,5}/\S*$")
CONTENT_TYPES = {".mp4": "video/mp4", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
                 ".html": "text/html; charset=utf-8", ".json": "application/json"}
SECURITY_HEADERS = {"X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer"}
INDEX_CSP = ("default-src 'self'; img-src 'self' data:; media-src 'self'; style-src 'self' 'unsafe-inline'; "
             "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
SIDECAR_SECTIONS = ("models", "datasets", "runs")
WATCHDOG_MS = 500


def find_static_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


def read_cut_url(path: str) -> Optional[str]:
    """URL of the cutting UI from ``cut_ui_url_file`` (first line; only an http://127.0.0.1|localhost:PORT/ URL is accepted)."""
    if not path:
        return None
    try:
        with open(os.path.expanduser(path), "r", encoding="utf-8") as f:
            line = f.readline(2000).strip()
    except OSError:
        return None
    return line if CUT_URL_RE.match(line) else None


# ---------------------------------------------------------------------------------------------------------- context
class Context:
    """Everything the handlers need.  ``robot`` is the hook for a future robot page (None for now)."""

    def __init__(self, catalog: Catalog, auth: Auth, jobs: Optional[JobRegistry] = None, viewer: Optional[RerunViewer] = None,
                 python: Optional[str] = None, display_check: Callable[[], bool] = display_available,
                 robot_factory: Optional[Callable[[Catalog], object]] = None, ros_check=None,
                 model_server: Optional[ModelServer] = None, model_imports=None):
        self.catalog, self.auth = catalog, auth
        self.jobs = jobs or JobRegistry()
        self.viewer = viewer or RerunViewer()
        kw = {"python": python} if python else {}
        self.models = model_server or ModelServer(catalog)       # one inference server at a time (no command runs until it is used)
        self.actions = Actions(catalog, self.jobs, self.viewer, display_check=display_check, models=self.models, imports=model_imports, **kw)
        self.display_check = display_check
        self._robot_factory, self._ros_check = robot_factory, ros_check
        self._robot = None                    # RobotManager, built on first use (the robot page); see the `robot` property
        self._robot_api = None
        self._robot_error = None
        self._robot_lock = threading.Lock()
        self.pages = PageRegistry()
        self._watchdog_stop = False
        self._watchdog_busy = threading.Event()
        self.watchdog_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vh-watchdog")
        self.robot_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vh-robot")           # status polls
        self.robot_action_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="vh-robot-act")  # plan / stack / confirm
        self.catalog_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="vh-catalog")
        self.media_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="vh-media")
        self.action_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="vh-action")
        self.model_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vh-model")           # model server status polls
        self.stop_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vh-stop")     # reserved: future robot stop
        self.rec_video = RecVideo(catalog.store, getattr(catalog.cfg, "rec_video_cache_gb", 5.0))
        self._video_paths = {}
        self._video_lock = threading.Lock()

    # -- robot (MOCK ONLY in this version)
    def _build_robot(self):
        if self._robot_factory is not None:
            return self._robot_factory(self.catalog)
        from .robot import targets as T
        from .robot.manager import RobotManager
        path = self.catalog.cfg.targets_config or T.DEFAULT_CONFIG
        return RobotManager(path, self.catalog.store.runs_dir)

    @property
    def robot(self):
        """The RobotManager (None when its configuration or the store cannot be used: ``robot_error`` says why)."""
        with self._robot_lock:
            if self._robot is None and self._robot_error is None:
                try:
                    self._robot = self._build_robot()
                    kw = {"ros_check": self._ros_check} if self._ros_check else {}
                    self._robot_api = RobotApi(self.catalog, self._robot, models=self.models, **kw)
                    pa = getattr(self._robot, "policy_active", None)
                    sa = self._robot_api.script_active
                    if pa is not None:                                # a model run (or a script run) uses the inference server: it can not be unloaded meanwhile
                        self.models.busy = lambda pa=pa, sa=sa: bool(pa() or sa())
                    else:
                        self.models.busy = sa
                    self.models.outside_blocker = self._robot_api.hub_activity_text
                except Exception as e:  # noqa: BLE001 - TargetError, OSError ...: the rest of the app must keep working
                    self._robot_error = f"the robot page is not available: {type(e).__name__}: {e}"
            return self._robot

    @property
    def robot_api(self) -> Optional[RobotApi]:
        self.robot
        return self._robot_api

    @property
    def robot_error(self) -> Optional[str]:
        self.robot
        return self._robot_error

    def robot_summary(self) -> dict:
        if self._robot_api is None:
            return {"job_state": "idle", "stacks": {}}
        try:
            return self._robot_api.summary()
        except Exception:  # noqa: BLE001
            return {"job_state": "unknown", "stacks": {}}

    def watchdog_once(self) -> None:
        """One watchdog pass (runs on ``watchdog_pool``; never on the IOLoop).  Skipped while the previous pass is still running."""
        api = self._robot_api
        if api is None or self._watchdog_stop or self._watchdog_busy.is_set():
            return
        self._watchdog_busy.set()
        try:
            api.watchdog_tick()
        except Exception:  # noqa: BLE001
            LOG.exception("robot watchdog")
        finally:
            self._watchdog_busy.clear()

    def watchdog_callback(self) -> None:
        if self._watchdog_stop or self._robot_api is None or self._watchdog_busy.is_set():
            return
        try:
            self.watchdog_pool.submit(self.watchdog_once)
        except RuntimeError:
            pass                                                   # pools are shut down

    def shutdown_script_run(self) -> None:
        """Ctrl+C to a running script (then SIGTERM / SIGKILL, bounded) before anything else stops: it never outlives the hub."""
        api = self._robot_api
        if api is not None and api.script is not None:
            LOG.info("script run shutdown: %s", api.script.shutdown())

    def shutdown_robot(self) -> None:
        self._watchdog_stop = True
        with self._robot_lock:
            r = self._robot
        if r is not None:
            left = r.shutdown()
            LOG.info("robot shutdown: %s", left)

    # -- composed calls (all run on a pool thread)
    def overview(self, client_ip: Optional[str] = None, host: Optional[str] = None) -> dict:
        ov = self.catalog.overview()
        ov["hub"] = {"cut_ui_url": read_cut_url(self.catalog.cfg.cut_ui_url_file), "display": bool(self.display_check()),
                     "rerun": self.viewer.info(), "robot": self._robot is not None}
        a = self.auth
        lan = {"on": bool(a.lan_addr), "url": a.lan_base(), "via_lan": False, "client_ip": None}
        if a.lan_addr and host is not None:
            lan["via_lan"] = host == f"{a.lan_addr}:{a.port}"
            lan["client_ip"] = client_ip
        ov["hub"]["lan"] = lan                       # no token in here
        return ov

    def dataset_entry(self, dataset_id: str) -> dict:
        for d in self.catalog.list_datasets():
            if d["id"] == dataset_id:
                return d
        raise NotFound(f"unknown dataset {dataset_id!r}")

    def dataset_page(self, dataset_id: str) -> dict:
        entry = self.dataset_entry(dataset_id)
        eps = self.catalog.dataset_episodes(dataset_id)
        q = quality_summary(self.catalog.cfg.store_dir, dataset_id)
        for e in eps:
            e["quality"] = (q["episodes"].get(e.get("name")) if q else None)
        return {"dataset": entry, "episodes": eps, "quality": q}

    def known_id(self, section: str, entry_id: str) -> bool:
        c = self.catalog
        items = {"datasets": c.list_datasets, "models": c.list_models, "runs": c.list_runs}[section]
        if any(i["id"] == entry_id for i in items()):
            return True
        if section == "runs":                      # a hub script run that ended within the cache time is not in the cached list yet: look once more, fresh
            c.invalidate()
            return any(i["id"] == entry_id for i in items())
        return False

    def dataset_video(self, dataset_id: str, episode: int, key: str) -> str:
        ck = (dataset_id, episode, key)
        with self._video_lock:
            p = self._video_paths.get(ck)
        if p and os.path.isfile(p):
            return p
        rel = self.catalog.episode_video_relpath(dataset_id, episode, key)
        p = self.catalog.resolve_media("dataset", dataset_id, rel)
        with self._video_lock:
            if len(self._video_paths) > 200:
                self._video_paths.clear()
            self._video_paths[ck] = p
        return p

    def shutdown_pools(self) -> None:
        self._watchdog_stop = True
        for pool in (self.catalog_pool, self.media_pool, self.action_pool, self.stop_pool, self.model_pool, self.robot_pool, self.robot_action_pool, self.watchdog_pool):
            pool.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------------------------------------------------- handlers
class Base(tornado.web.RequestHandler):
    @property
    def ctx(self) -> Context:
        return self.application.settings["ctx"]

    def set_default_headers(self):
        for k, v in SECURITY_HEADERS.items():
            self.set_header(k, v)
        self.set_header("Cache-Control", "no-store")

    def fail(self, status, message):
        self.set_status(status)
        self.set_header("Content-Type", "application/json")
        self.finish(json.dumps({"ok": False, "message": message}))

    def write_error(self, status_code, **kwargs):
        if not self._finished:
            self.fail(status_code, self._reason)

    async def run(self, pool, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(pool, functools.partial(fn, *args))


class ApiHandler(Base):
    def prepare(self):
        auth = self.ctx.auth
        if not auth.host_ok(self.request.headers.get("Host")):
            self.fail(403, "bad Host header")
        elif not auth.valid(self.request.headers.get("X-Token")):
            self.fail(401, "missing or wrong token")
        elif self.request.method == "POST" and not auth.origin_ok(self.request.headers.get("Origin")):
            self.fail(403, "bad Origin")

    def page_id(self):
        pid = self.request.headers.get("X-Page-Id")
        return pid if page_id_ok(pid) and self.ctx.pages.known(pid) else None

    def reply(self, obj, status=200):
        self.set_status(status)
        self.set_header("Content-Type", "application/json")
        try:
            text = json.dumps(obj, allow_nan=False)
        except (ValueError, TypeError):
            text = json.dumps(jsonable(obj), allow_nan=False)
        self.finish(text)

    async def call(self, pool, fn, *args, status=200):
        """Run a blocking call on ``pool`` and reply with its JSON result; known errors become 4xx."""
        try:
            out = await self.run(pool, fn, *args)
        except NotFound as e:
            return self.fail(404, str(e))
        except MediaError as e:
            return self.fail(e.status, str(e))
        except SidecarError as e:
            return self.fail(400, str(e))
        except RuntimeError as e:
            if "shutdown" in str(e):
                return self.fail(503, "server is shutting down")
            LOG.exception("api error")
            return self.fail(500, "internal error (see the server log)")
        except Exception:  # noqa: BLE001
            LOG.exception("api error")
            return self.fail(500, "internal error (see the server log)")
        self.reply(out, status)

    def arg(self, name: str, required: bool = True, default: Optional[str] = None) -> Optional[str]:
        v = self.get_query_argument(name, default)
        if required and (v is None or v == ""):
            raise tornado.web.HTTPError(400, reason=f"missing query argument {name!r}")
        return v

    def int_arg(self, name: str, default: Optional[int] = None, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
        raw = self.get_query_argument(name, None)
        if raw is None or raw == "":
            if default is None:
                raise tornado.web.HTTPError(400, reason=f"missing query argument {name!r}")
            return default
        try:
            v = int(raw)
        except ValueError:
            raise tornado.web.HTTPError(400, reason=f"{name!r} must be an integer")
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise tornado.web.HTTPError(400, reason=f"{name!r} out of range")
        return v

    def json_body(self) -> dict:
        try:
            body = json.loads(self.request.body) if self.request.body.strip() else {}
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise tornado.web.HTTPError(400, reason="body must be a JSON object")
        return body


class Overview(ApiHandler):
    async def get(self):
        await self.call(self.ctx.catalog_pool, self.ctx.overview, self.request.remote_ip, self.request.headers.get("Host"))


class Datasets(ApiHandler):
    async def get(self):
        await self.call(self.ctx.catalog_pool, self.ctx.catalog.list_datasets)


class DatasetH(ApiHandler):
    async def get(self):
        await self.call(self.ctx.catalog_pool, self.ctx.dataset_page, self.arg("id"))


class EpisodeH(ApiHandler):
    async def get(self):
        did, ep = self.arg("id"), self.int_arg("episode", lo=0)
        mp = self.int_arg("max_points", 2000, lo=50, hi=20000)
        await self.call(self.ctx.catalog_pool, self.ctx.catalog.episode_series, did, ep, mp)


class Models(ApiHandler):
    async def get(self):
        await self.call(self.ctx.catalog_pool, self.ctx.catalog.list_models)


class ModelH(ApiHandler):
    async def get(self):
        await self.call(self.ctx.catalog_pool, self.ctx.catalog.model_detail, self.arg("id"))


class Runs(ApiHandler):
    async def get(self):
        await self.call(self.ctx.catalog_pool, self.ctx.catalog.list_runs)


class RunH(ApiHandler):
    async def get(self):
        await self.call(self.ctx.catalog_pool, self.ctx.catalog.run_detail, self.arg("id"))


class Reports(ApiHandler):
    async def get(self):
        await self.call(self.ctx.catalog_pool, self.ctx.catalog.list_reports)


class ReportH(ApiHandler):
    async def get(self):
        await self.call(self.ctx.catalog_pool, self.ctx.catalog.read_report_text, self.arg("id"), self.arg("path", False) or None)


class JobsH(ApiHandler):
    async def get(self):
        ctx = self.ctx
        robot = await self.run(ctx.catalog_pool, ctx.robot_summary)       # may refresh the catalog memo: never on the IOLoop
        self.reply({"jobs": ctx.jobs.snapshot(), "rerun": ctx.viewer.info(), "robot": robot})


class ModelServerH(ApiHandler):
    """``GET /api/model_server[?model=ID]``: state of the one inference server (see ``ModelServer.status``); with ``model`` also its ``copies``."""

    async def get(self):
        await self.call(self.ctx.model_pool, self.ctx.models.status, self.arg("model", False))


class ModelImportsH(ApiHandler):
    """``GET /api/model_imports``: the archives in the inbox folders, the running / last import, the last inspected file, models without run settings."""

    async def get(self):
        await self.call(self.ctx.catalog_pool, self.ctx.actions.imports.status)


class SessionH(ApiHandler):
    """Sets the media cookie (a separate secret, HttpOnly + SameSite=Strict, only sent to /media)."""

    def post(self):
        self.set_cookie(COOKIE_NAME, self.ctx.auth.media_secret, path="/media", httponly=True, samesite="Strict")
        self.reply({"ok": True})


class SidecarH(ApiHandler):
    async def post(self):
        body = self.json_body()
        section, eid, fields = body.get("section"), body.get("id"), body.get("fields")
        if section not in SIDECAR_SECTIONS:
            return self.fail(400, f"section must be one of {list(SIDECAR_SECTIONS)}")
        if not isinstance(eid, str) or not eid:
            return self.fail(400, "id must be a non-empty string")
        if not isinstance(fields, dict) or not fields:
            return self.fail(400, "fields must be a non-empty object")
        extra = sorted(set(body) - {"section", "id", "fields"})
        if extra:
            return self.fail(400, f"unexpected field(s): {', '.join(extra)}")
        ctx = self.ctx

        def work():
            if not ctx.known_id(section, eid):
                raise SidecarError(f"unknown {section[:-1]} id {eid!r}")
            return {"ok": True, "entry": ctx.catalog.update_sidecar(section, eid, fields)}
        await self.call(ctx.catalog_pool, work)


class ActionH(ApiHandler):
    async def post(self):
        body = self.json_body()
        ctx = self.ctx

        def work(b):
            if isinstance(b, dict) and b.get("action") == "stop_outside_server":
                ctx.robot                                   # build the robot API first: it wires the "a script run / robot job is active" refusal
            return ctx.actions.dispatch(b)
        try:
            status, reply = await self.run(ctx.action_pool, work, body)
        except RuntimeError:
            return self.fail(503, "server is shutting down")
        except Exception:  # noqa: BLE001
            LOG.exception("action error")
            return self.fail(500, "internal error (see the server log)")
        self.reply(reply, status)


class RobotStatus(ApiHandler):
    async def get(self):
        ctx = self.ctx
        api = ctx.robot_api
        if api is None:
            return self.reply({"error": ctx.robot_error, "ros": {"available": False, "reason": ctx.robot_error}, "targets": [], "job": {"state": "idle"},
                               "control": {"is_controller": False, "other_active": False}, "warnings": []})
        since = self.get_query_argument("script_since", None)
        await self.call(ctx.robot_pool, api.status, self.page_id(), since)


class RobotPage(ApiHandler):
    """Issues a fresh page id (one per page load).  The browser keeps it in a JS variable only: a reload or a duplicated tab gets
    a new id and is read-only until it takes control again."""

    def post(self):
        self.reply({"page_id": self.ctx.pages.issue()})


class RobotAction(ApiHandler):
    async def post(self):
        body = self.json_body()
        ctx = self.ctx
        api = ctx.robot_api
        if api is None:
            return self.fail(409, ctx.robot_error or "the robot page is not available")
        try:
            status, reply = await self.run(ctx.robot_action_pool, api.dispatch, body, self.page_id(), self.request.remote_ip)
        except RuntimeError:
            return self.fail(503, "server is shutting down")
        except Exception:  # noqa: BLE001
            LOG.exception("robot action error")
            return self.fail(500, "internal error (see the server log)")
        self.reply(reply, status)


class RobotStop(ApiHandler):
    """Software stop: any page with a valid token, its own reserved pool, answers at once.  NOT an emergency stop."""

    async def post(self):
        ctx = self.ctx
        api = ctx.robot_api
        if api is None:
            return self.reply({"ok": True, "job_signalled": False, "agent_targets": [], "note": "no robot manager: nothing to stop"})
        try:
            reply = await self.run(ctx.stop_pool, api.stop)
        except RuntimeError:
            return self.fail(503, "server is shutting down")
        self.reply(reply)


class Favicon(tornado.web.RequestHandler):
    def get(self):
        self.set_status(204)
        self.set_header("Cache-Control", "max-age=86400")


class ApiNotFound(ApiHandler):
    def get(self, *_):
        self.fail(404, "no such API route")

    post = get


# ----------------------------------------------------------------------------------------------------- media + Range
def parse_range(header: Optional[str], size: int):
    """``None`` -> serve everything (no / ignored Range header); ``(start, end)`` inclusive -> 206; ``"bad"`` -> 416.
    Supports ``a-b``, ``a-`` and the suffix form ``-n``; a multi-range request is answered with the whole file."""
    if not header:
        return None
    m = re.fullmatch(r"\s*bytes\s*=\s*(\d*)\s*-\s*(\d*)\s*", header)
    if not m:
        return None                                    # malformed or multi-range: ignore, RFC 7233 allows a full reply
    a, b = m.group(1), m.group(2)
    if a == "" and b == "":
        return None
    if a == "":                                        # suffix: the last n bytes
        n = int(b)
        if n == 0 or size == 0:
            return "bad"
        return (max(0, size - n), size - 1)
    start = int(a)
    if start >= size:
        return "bad"
    end = size - 1 if b == "" else min(int(b), size - 1)
    if end < start:
        return None
    return (start, end)


class MediaHandler(Base):
    """Auth: Host check + media cookie.  Subclasses implement ``resolve()`` (runs in the media pool) -> (path, extra headers)."""

    def prepare(self):
        auth = self.ctx.auth
        if not auth.host_ok(self.request.headers.get("Host")):
            self.fail(403, "bad Host header")
        elif not auth.media_ok(self.get_cookie(COOKIE_NAME)):
            self.fail(401, "media cookie missing: reload the page")

    def q(self, name: str) -> str:
        v = self.get_query_argument(name, "")
        if not v:
            raise tornado.web.HTTPError(400, reason=f"missing query argument {name!r}")
        return v

    def resolve(self) -> str:
        raise NotImplementedError

    def extra_headers(self, path: str) -> dict:
        return {}

    async def head(self):
        await self._serve(False)

    async def get(self):
        await self._serve(True)

    async def _serve(self, with_body: bool):
        ctx = self.ctx
        try:
            path = await self.run(ctx.media_pool, self.resolve)
            size = await self.run(ctx.media_pool, lambda: os.stat(path).st_size)
        except MediaError as e:
            return self.fail(e.status, str(e))
        except NotFound as e:
            return self.fail(404, str(e))
        except tornado.web.HTTPError:
            raise
        except RuntimeError:
            return self.fail(503, "server is shutting down")
        except OSError:
            return self.fail(404, "not found")
        ext = os.path.splitext(path)[1].lower()
        ctype = CONTENT_TYPES.get(ext) or mimetypes.guess_type(path)[0] or "application/octet-stream"
        rng = parse_range(self.request.headers.get("Range"), size)
        self.set_header("Content-Type", ctype)
        self.set_header("Accept-Ranges", "bytes")
        self.set_header("Cache-Control", "private, no-cache")
        for k, v in self.extra_headers(path).items():
            self.set_header(k, v)
        if rng == "bad":
            self.set_status(416)
            self.set_header("Content-Range", f"bytes */{size}")
            self.set_header("Content-Length", "0")
            return self.finish()
        if rng is None:
            start, end = 0, size - 1
        else:
            start, end = rng
            self.set_status(206)
            self.set_header("Content-Range", f"bytes {start}-{end}/{size}")
        length = max(0, end - start + 1)
        self.set_header("Content-Length", str(length))
        if not with_body or length == 0:
            return self.finish()
        try:
            f = await self.run(ctx.media_pool, open, path, "rb")
        except OSError:
            return self.fail(404, "not readable")
        try:
            await self.run(ctx.media_pool, f.seek, start)
            left = length
            while left > 0:
                chunk = await self.run(ctx.media_pool, f.read, min(CHUNK, left))
                if not chunk:
                    break
                left -= len(chunk)
                self.write(chunk)
                await self.flush()
        except (tornado.iostream.StreamClosedError, RuntimeError):
            return                                      # the client went away (seek, page change) or the server stops
        finally:
            f.close()
        self.finish()


class DatasetVideo(MediaHandler):
    def resolve(self):
        return self.ctx.dataset_video(self.q("id"), self._int("episode"), self.q("key"))

    def _int(self, name):
        try:
            return int(self.q(name))
        except ValueError:
            raise tornado.web.HTTPError(400, reason=f"{name!r} must be an integer")


class RunImage(MediaHandler):
    def resolve(self):
        return self.ctx.catalog.resolve_media("run", self.q("id"), self.q("name"))


class RunVideo(MediaHandler):
    def resolve(self):
        name = self.get_query_argument("name", "")
        if name:
            return self.ctx.catalog.resolve_media("run", self.q("id"), name)
        return self.ctx.catalog.resolve_media("run_video", self.q("id"), "")


class RunRecMedia(MediaHandler):
    """The top-level media of a recorder folder (camera videos, overview.jpg, attention video / plots).  The request names a run id and one file name;
    the catalog serves it only when the scan listed that name for that run (no path, no ``..``, no link out of the folder)."""

    def resolve(self):
        p = self.ctx.catalog.resolve_media("run_rec", self.q("id"), self.q("name"))
        try:
            return self.ctx.rec_video.path_for(p)          # an MPEG-4 mp4 is served as its cached H.264 copy (made on the first request)
        except ConversionTimeout as e:
            raise MediaError(str(e), 504)


class ReportMedia(MediaHandler):
    def resolve(self):
        return self.ctx.catalog.resolve_media("report", self.q("id"), self.q("path"))


class ScriptRunMedia(MediaHandler):
    """Snapshots, the colleague's reference photos and guide, and console.log of a script run.  The path comes from the profile / the run
    list (``ScriptRunner.media_path``); the request only chooses among known names."""

    def resolve(self):
        api = self.ctx.robot_api
        sr = api.script if api is not None else None
        p = sr.media_path(self.q("what"), self.get_query_argument("run", None), self.get_query_argument("model", None), self.get_query_argument("name", None)) if sr else None
        if not p:
            raise MediaError("not a script-run file", 404)
        if not os.path.isfile(p):
            raise MediaError("not found", 404)
        return p

    def extra_headers(self, path):
        h = {"Content-Security-Policy": "sandbox"} if path.lower().endswith(".html") else {}
        if path.lower().endswith(".log"):
            h["Content-Type"] = "text/plain; charset=utf-8"
        return h


class QualityMedia(MediaHandler):
    def resolve(self):
        return resolve_quality(self.ctx.catalog, self.q("id"), self.q("path"))

    def extra_headers(self, path):
        # report.html is generated third-party-ish HTML: sandbox = no scripts, opaque origin, no forms/popups
        return {"Content-Security-Policy": "sandbox"} if path.lower().endswith(".html") else {}


# ------------------------------------------------------------------------------------------------- index and static
class Index(tornado.web.RequestHandler):
    """The page carries no data (public on localhost); everything it fetches needs the token."""

    def get(self):
        sd = self.application.settings["static_dir"]
        path = os.path.join(sd, "index.html")
        if not os.path.isfile(path):
            self.set_status(404)
            return self.finish("index.html not found")
        for k, v in SECURITY_HEADERS.items():
            self.set_header(k, v)
        self.set_header("Cache-Control", "no-store")
        self.set_header("Content-Security-Policy", INDEX_CSP)
        with open(path, "rb") as f:
            page = f.read()
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.finish(versioned_assets(page, sd))


def versioned_assets(page: bytes, static_dir: str) -> bytes:
    """/static/x.js -> /static/x.js?v=<mtime> for every .js/.css that exists, so a changed UI is never served from cache."""
    try:
        names = [n for n in os.listdir(static_dir) if n.endswith((".js", ".css"))]
    except OSError:
        return page
    for name in names:
        try:
            v = str(os.stat(os.path.join(static_dir, name)).st_mtime_ns).encode()
        except OSError:
            continue
        page = page.replace(b'"/static/' + name.encode() + b'"', b'"/static/' + name.encode() + b'?v=' + v + b'"')
    return page


class StaticHandler(tornado.web.StaticFileHandler):
    def get_cache_time(self, path, modified, mime_type):
        if path.startswith("fonts/") and "v" not in self.request.arguments:
            return 86400                      # referenced unversioned from style.css
        return super().get_cache_time(path, modified, mime_type)      # versioned (?v=): Tornado's long cache; else 0

    def set_extra_headers(self, path):
        if "v" not in self.request.arguments and not path.startswith("fonts/"):
            self.set_header("Cache-Control", "no-cache")      # an unversioned asset is always revalidated
        self.set_header("X-Content-Type-Options", "nosniff")


def _log_request(handler):
    if handler.get_status() < 400 and (handler.request.path.startswith(("/media/", "/static/", "/api/jobs"))):
        return
    LOG.info("%d %s %s", handler.get_status(), handler.request.method, handler.request.path)


class Forbidden(tornado.web.RequestHandler):
    """Answer for a client outside 127.0.0.1 / the LAN subnet: 403, nothing else is touched."""
    SUPPORTED_METHODS = ("GET", "HEAD", "POST", "PUT", "DELETE", "PATCH", "OPTIONS")

    def prepare(self):
        self.set_status(403)
        self.set_header("Content-Type", "application/json")
        self.finish(json.dumps({"ok": False, "message": "client address not allowed"}))


class GuardedApp(tornado.web.Application):
    """Checks the source address of every connection before routing (index, /static, /media and /api alike) and logs each
    new remote client once."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._seen_clients = set()
        self._seen_refused = set()

    def find_handler(self, request, **kwargs):
        auth = self.settings["ctx"].auth
        ip = request.remote_ip
        if not auth.client_ok(ip):
            if ip not in self._seen_refused and len(self._seen_refused) < 1000:
                self._seen_refused.add(ip)
                LOG.warning("refused client %s (outside the allowed network)", ip)
            return self.get_handler_delegate(request, Forbidden)
        if ip != "127.0.0.1" and ip not in self._seen_clients and len(self._seen_clients) < 1000:
            self._seen_clients.add(ip)
            LOG.info("LAN client %s connected", ip)
        return super().find_handler(request, **kwargs)


def make_app(ctx: Context, static_dir: Optional[str] = None):
    static_dir = static_dir or find_static_dir()
    routes = [
        (r"/", Index),
        (r"/static/(.*)", StaticHandler, {"path": static_dir}),
        (r"/api/overview", Overview),
        (r"/api/datasets", Datasets),
        (r"/api/dataset", DatasetH),
        (r"/api/episode", EpisodeH),
        (r"/api/models", Models),
        (r"/api/model", ModelH),
        (r"/api/runs", Runs),
        (r"/api/run", RunH),
        (r"/api/reports", Reports),
        (r"/api/report", ReportH),
        (r"/api/jobs", JobsH),
        (r"/api/model_server", ModelServerH),
        (r"/api/model_imports", ModelImportsH),
        (r"/api/session", SessionH),
        (r"/api/sidecar", SidecarH),
        (r"/api/action", ActionH),
        (r"/api/robot", RobotStatus),
        (r"/api/robot/page", RobotPage),
        (r"/api/robot/action", RobotAction),
        (r"/api/robot/stop", RobotStop),
        (r"/favicon.ico", Favicon),
        (r"/api/.*", ApiNotFound),
        (r"/media/dataset_video", DatasetVideo),
        (r"/media/run_image", RunImage),
        (r"/media/run_video", RunVideo),
        (r"/media/run_rec", RunRecMedia),
        (r"/media/report", ReportMedia),
        (r"/media/quality", QualityMedia),
        (r"/media/script_run", ScriptRunMedia),
    ]
    # gzip only when started with --lan (Wi-Fi clients); never for a localhost-only hub
    app = GuardedApp(routes, ctx=ctx, static_dir=static_dir, log_function=_log_request,
                     compress_response=bool(getattr(ctx.auth, "lan_addr", None)))
    try:                                                          # needs the running IOLoop (make_app is called inside it)
        wd = tornado.ioloop.PeriodicCallback(ctx.watchdog_callback, WATCHDOG_MS)
        wd.start()
        app.settings["watchdog"] = wd
    except Exception:  # noqa: BLE001 - no current loop (a unit test): the pure RobotApi.watchdog_tick is tested directly
        LOG.debug("robot watchdog not started", exc_info=True)
    return app


# ----------------------------------------------------------------------------------------------------------- shutdown
def run_shutdown(steps: List[Tuple[str, Callable[[], None]]], log: Callable[[str], None],
                 budget_s: float = SHUTDOWN_BUDGET_S, clock: Callable[[], float] = time.monotonic) -> dict:
    """Run the shutdown steps in order, each on a helper thread, so the sequence ends within ``budget_s`` even if one hangs."""
    t0 = clock()
    results = {}
    log(f"vla_hub shutting down (budget {budget_s:.1f} s)")
    for name, fn in steps:
        remaining = budget_s - (clock() - t0)
        if remaining <= 0.05:
            results[name] = "skipped"
            log(f"shutdown step {name}: skipped (out of time)")
            continue
        out = {}

        def work(fn=fn, out=out):
            try:
                fn()
                out["r"] = "ok"
            except Exception as e:  # noqa: BLE001
                out["r"] = f"error: {e}"
        t = threading.Thread(target=work, name=f"shutdown-{name}", daemon=True)
        t.start()
        t.join(remaining)
        results[name] = out.get("r", "timeout")
        log(f"shutdown step {name}: {results[name]}")
    log(f"vla_hub shutdown finished in {clock() - t0:.2f} s")
    return results


def shutdown_steps(ctx: Context, extra: Optional[List[Tuple[str, Callable[[], None]]]] = None):
    steps = [("script run", ctx.shutdown_script_run), ("robot", ctx.shutdown_robot), ("jobs", lambda: ctx.jobs.shutdown(2.5)), ("model server", lambda: ctx.models.shutdown(2.5)), ("rerun viewer", lambda: ctx.viewer.stop(2.0)),
             ("catalog", ctx.catalog.close), ("pools", ctx.shutdown_pools)]
    return steps + list(extra or [])
