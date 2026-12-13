"""The whitelisted actions of ``POST /api/action`` and the helpers behind them.

Only these actions exist: ``refresh``, ``open_rerun``, ``close_rerun``, ``quality_report``, ``cancel_job``, ``load_model``,
``unload_model``, ``stop_outside_server``, ``copy_model_local``, ``cancel_model_copy``, ``remove_model_copy``, ``inspect_model_archive``, ``import_model``, ``setup_model_runs``, ``set_model_image_fit`` (model_import.py).  They take catalog
ids (dataset id, episode number, job kind); there is no command, no path and no extra field passthrough: an unknown action
or an unexpected field is a 400.  Every path used here comes out of the catalog or is built from the store dir.

``quality_report``  ``nice -n 19 python3 tools/mocap_dataset/quality_report.py <dataset> --out <store>/quality/<safe id>/``
                    (written to a temporary folder first and swapped in only when the script succeeded).
``open_rerun``      one long-lived ``rerun --port N --bind 127.0.0.1`` viewer owned by this server (own session, recorded pgid),
                    plus a short job ``rerun_view.py <dataset> --episode N --connect <viewer url>`` per click.
"""
import hashlib
import json
import os
import re
import shutil
import socket
import sys
import threading
import time
from typing import Callable, Optional, Tuple

from .catalog import Catalog, MediaError, NotFound
from .jobs import JobBusy, JobRegistry, ManagedProcess
from .model_import import ImportRefused, ModelImports
from .model_server import ModelServer, ModelServerError

ACTIONS = {
    "refresh": (),
    "open_rerun": ("id", "episode"),
    "close_rerun": (),
    "quality_report": ("id",),
    "cancel_job": ("kind", "id"),
    "load_model": ("model", "profile", "stub", "step"),
    "unload_model": (),
    "stop_outside_server": ("backend", "pid"),
    "copy_model_local": ("model_id", "step", "location"),
    "cancel_model_copy": (),
    "remove_model_copy": ("model_id", "step", "location"),
    "inspect_model_archive": ("inbox", "name"),
    "import_model": ("inbox", "name", "id", "runs_like", "instruction", "local_copy", "image_fit"),
    "setup_model_runs": ("id", "runs_like", "instruction"),
    "set_model_image_fit": ("model_id", "value"),
}
QUALITY_EXTS = (".html", ".png", ".json")
VIEWER_WAIT_S = 20.0


class ActionError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


# ------------------------------------------------------------------------------------------------ quality reports
def safe_id(dataset_id: str) -> str:
    """Folder name for a dataset id (ids contain ``/``): readable part + a hash so that different ids never collide."""
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", dataset_id).strip("._") or "dataset"
    return f"{base[:80]}-{hashlib.sha1(dataset_id.encode('utf-8')).hexdigest()[:8]}"


def quality_dir(store_dir: str, dataset_id: str) -> str:
    return os.path.join(store_dir, "quality", safe_id(dataset_id))


def quality_summary(store_dir: str, dataset_id: str) -> Optional[dict]:
    """Summary of ``<store>/quality/<safe id>/report.json`` (None when no report exists): per-episode keep/review flag and
    reasons, counts, which files can be linked."""
    d = quality_dir(store_dir, dataset_id)
    rp = os.path.join(d, "report.json")
    try:
        with open(rp, "r", encoding="utf-8") as f:
            data = json.load(f)
        mtime = os.stat(rp).st_mtime
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    eps = {}
    for i, e in enumerate(data.get("episodes") or []):
        if not isinstance(e, dict) or not isinstance(e.get("name"), str):
            continue
        reasons = [str(x) for x in e.get("reasons") or []]
        png = f"ep_{e['name']}.png"
        eps[e["name"]] = {"flag": e.get("flag") if e.get("flag") in ("keep", "review") else None, "reasons": reasons,
                          "index": e.get("episode_index", i), "plot": png if os.path.isfile(os.path.join(d, png)) else None}
    counts = {"keep": sum(1 for v in eps.values() if v["flag"] == "keep"),
              "review": sum(1 for v in eps.values() if v["flag"] == "review"), "episodes": len(eps)}
    imgs = [n for n in ("overview_j4_j6.png", "jitter_psd.png", "jitter_timeseries.png", "box_pose.png")
            if os.path.isfile(os.path.join(d, n))]
    hold = data.get("holdout") if isinstance(data.get("holdout"), dict) else None
    return {"generated_epoch": mtime, "arm": data.get("arm"), "counts": counts, "episodes": eps,
            "html": "report.html" if os.path.isfile(os.path.join(d, "report.html")) else None, "images": imgs,
            "holdout_text": hold.get("text") if hold else None}


def resolve_quality(catalog: Catalog, dataset_id: str, relpath: str) -> str:
    """Checked path of a file inside the dataset's quality folder (same rules as ``Catalog.resolve_media``: no absolute
    path, no ``..``, no escape through links, extension whitelist)."""
    ids = {d["id"] for d in catalog.list_datasets()}
    if dataset_id not in ids:
        raise MediaError("unknown dataset", 404)
    return Catalog._safe_join(quality_dir(catalog.cfg.store_dir, dataset_id), relpath, QUALITY_EXTS)


# ------------------------------------------------------------------------------------------------------ the viewer
def display_available(env=None) -> bool:
    env = os.environ if env is None else env
    return bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def port_open(port: int, timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


class RerunViewer:
    """ONE viewer process owned by the server.  ``ensure()`` starts it on first use (explicit loopback port, own session)
    and reuses it while it lives; ``stop()`` terminates its process group."""

    def __init__(self, rerun_bin: Optional[str] = None, env: Optional[dict] = None, wait_s: float = VIEWER_WAIT_S,
                 port_factory: Callable[[], int] = free_port, extra_args=("--memory-limit", "6GB")):
        self.rerun_bin = rerun_bin
        self.env = dict(env or {})
        self.wait_s = wait_s
        self.port_factory = port_factory
        self.extra_args = tuple(extra_args)
        self.proc = ManagedProcess("rerun-viewer")
        self.port: Optional[int] = None
        self._lock = threading.Lock()

    def _binary(self) -> str:
        cand = self.rerun_bin or shutil.which("rerun") or os.path.expanduser("~/.local/bin/rerun")
        if not cand or not os.path.isfile(cand) or not os.access(cand, os.X_OK):
            raise ActionError(409, "the 'rerun' viewer was not found (expected in PATH or ~/.local/bin/rerun)")
        return cand

    def url(self) -> Optional[str]:
        return f"rerun+http://127.0.0.1:{self.port}/proxy" if self.port else None

    def alive(self) -> bool:
        return self.proc.alive()

    def ensure(self) -> str:
        with self._lock:
            if self.proc.alive() and self.port and port_open(self.port):
                return self.url()
            if self.proc.alive():                     # alive but not answering: replace it
                self.proc.stop(2.0)
            port = self.port_factory()
            cmd = [self._binary(), "--port", str(port), "--bind", "127.0.0.1", *self.extra_args]
            r = self.proc.start(cmd, env=self.env)
            self.port = port
            deadline = time.monotonic() + self.wait_s
            while time.monotonic() < deadline:
                if not r.alive():
                    tail = " | ".join(r.tail_lines()[-3:])
                    self.port = None
                    raise ActionError(500, f"the Rerun viewer exited at start (code {r.returncode}): {tail}"[:400])
                if port_open(port):
                    return self.url()
                time.sleep(0.2)
            self.proc.stop(2.0)
            self.port = None
            raise ActionError(500, f"the Rerun viewer did not open port {port} within {self.wait_s:.0f} s")

    def stop(self, budget_s: float = 3.0) -> bool:
        was = self.proc.alive()
        self.proc.stop(budget_s)
        self.port = None if not self.proc.alive() else self.port
        return was

    def info(self) -> dict:
        r = self.proc.runner
        return {"running": self.proc.alive(), "url": self.url() if self.proc.alive() else None,
                "pid": r.pid if r is not None and self.proc.alive() else None, "started_epoch": self.proc.started_epoch}


# ------------------------------------------------------------------------------------------------------- dispatcher
class Actions:
    def __init__(self, catalog: Catalog, jobs: JobRegistry, viewer: RerunViewer, python: str = sys.executable,
                 display_check: Callable[[], bool] = display_available, models: Optional[ModelServer] = None,
                 imports: Optional[ModelImports] = None):
        self.catalog, self.jobs, self.viewer, self.python = catalog, jobs, viewer, python
        self.models = models
        self.imports = imports or ModelImports(catalog, jobs, python, model_server=models)
        self.display_check = display_check

    # -- helpers
    def _dataset(self, dataset_id) -> dict:
        if not isinstance(dataset_id, str) or not dataset_id:
            raise ActionError(400, "id must be a dataset id (string)")
        for d in self.catalog.list_datasets():
            if d["id"] == dataset_id:
                return d
        raise ActionError(404, f"unknown dataset {dataset_id!r}")

    def _script(self, name: str) -> str:
        p = os.path.join(self.catalog.cfg.mocap_dataset_dir, name)
        if not os.path.isfile(p):
            raise ActionError(500, f"{name} not found at {p}")
        return p

    # -- entry point
    def dispatch(self, body) -> Tuple[int, dict]:
        try:
            return 200, self._dispatch(body)
        except ActionError as e:
            return e.status, {"ok": False, "message": e.message}
        except JobBusy as e:
            return 409, {"ok": False, "message": str(e)}
        except NotFound as e:
            return 404, {"ok": False, "message": str(e)}
        except ModelServerError as e:
            return e.status, {"ok": False, "message": e.message}
        except ImportRefused as e:
            return e.status, {"ok": False, "message": e.message, "refused": e.status == 409}

    def _dispatch(self, body) -> dict:
        if not isinstance(body, dict):
            raise ActionError(400, "body must be a JSON object")
        action = body.get("action")
        if not isinstance(action, str) or action not in ACTIONS:
            raise ActionError(400, f"unknown action; allowed: {', '.join(ACTIONS)}")
        extra = sorted(set(body) - {"action"} - set(ACTIONS[action]))
        if extra:
            raise ActionError(400, f"unexpected field(s) for {action}: {', '.join(map(str, extra))}")
        return getattr(self, "a_" + action)(**{k: body[k] for k in ACTIONS[action] if k in body})

    # -- actions
    def a_refresh(self) -> dict:
        self.catalog.refresh()
        return {"ok": True, "message": "catalog refreshed"}

    def a_cancel_job(self, kind=None, id=None) -> dict:
        if kind not in self.jobs.kinds:
            raise ActionError(400, f"kind must be one of {list(self.jobs.kinds)}")
        if id is not None:
            if kind not in self.jobs.multi or not isinstance(id, str) or not id:
                raise ActionError(400, f"{kind} jobs have no id")
            if not self.jobs.cancel(f"{kind}:{id}"):
                raise ActionError(409, f"no {kind} job {id} is running")
            return {"ok": True, "message": f"{kind} {id} cancelled"}
        if kind in self.jobs.multi and len(self.jobs.running_jobs(kind)) > 1:
            raise ActionError(409, f"several {kind} jobs are running: say which one to cancel (id)")
        if not self.jobs.cancel(kind):
            raise ActionError(409, f"no {kind} job is running")
        return {"ok": True, "message": f"{kind} cancelled"}

    def a_close_rerun(self) -> dict:
        was = self.viewer.stop()
        return {"ok": True, "message": "Rerun viewer closed" if was else "no Rerun viewer was running"}

    def a_quality_report(self, id=None) -> dict:
        ds = self._dataset(id)
        script = self._script("quality_report.py")
        store = self.catalog.cfg.store_dir
        final = quality_dir(store, id)
        tmp = os.path.join(store, "quality", "." + os.path.basename(final) + ".running")
        if self.jobs.running("quality_report"):
            raise JobBusy("a quality_report job is already running")
        try:
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(os.path.dirname(final), exist_ok=True)
        except OSError as e:
            raise ActionError(500, f"cannot write to the store ({store}): {e}")
        cmd = ["nice", "-n", "19", self.python, script, ds["path"], "--out", tmp]
        arm = ds.get("active_arm")
        if isinstance(arm, str) and arm in ("arm_left", "arm_right"):
            cmd += ["--arm", arm]

        def finish(job, rc):
            if rc != 0 or not os.path.isfile(os.path.join(tmp, "report.json")):
                shutil.rmtree(tmp, ignore_errors=True)
                return None
            shutil.rmtree(final, ignore_errors=True)
            os.replace(tmp, final)
            s = quality_summary(store, id) or {}
            c = s.get("counts") or {}
            return True, f"report ready: {c.get('episodes', 0)} episodes, {c.get('keep', 0)} keep, {c.get('review', 0)} review"
        job = self.jobs.start("quality_report", cmd, label=f"Quality check: {id}", params={"id": id}, on_finish=finish)
        return {"ok": True, "message": "quality check started (runs at nice 19; a few minutes for large datasets)",
                "job": job.to_dict()}

    def a_open_rerun(self, id=None, episode=None) -> dict:
        ds = self._dataset(id)
        if isinstance(episode, bool) or not isinstance(episode, int):
            raise ActionError(400, "episode must be an integer")
        n = ds.get("episodes")
        if episode < 0 or (isinstance(n, int) and episode >= n):
            raise ActionError(400, f"episode must be 0..{(n - 1) if isinstance(n, int) else '?'}")
        if not self.display_check():
            raise ActionError(409, "no display: DISPLAY / WAYLAND_DISPLAY is not set in the environment of this server, "
                                   "so the Rerun viewer cannot open a window")
        script = self._script("rerun_view.py")
        if self.jobs.running("open_rerun"):
            raise JobBusy("an open_rerun job is already running")
        url = self.viewer.ensure()
        cmd = ["nice", "-n", "19", self.python, script, ds["path"], "--episode", str(episode), "--connect", url]
        job = self.jobs.start("open_rerun", cmd, label=f"Rerun: {id} episode {episode}", params={"id": id, "episode": episode})
        return {"ok": True, "message": "sending the episode to the Rerun viewer (the window opens on this PC's screen)",
                "job": job.to_dict(), "viewer": self.viewer.info()}

    def _models(self) -> ModelServer:
        if self.models is None:
            raise ActionError(409, "model loading is not available in this server")
        return self.models

    def a_load_model(self, model=None, profile=None, stub=False, step=None) -> dict:
        return self._models().load(model, profile, stub, step)

    def a_unload_model(self) -> dict:
        return self._models().unload()

    def a_stop_outside_server(self, backend=None, pid=None) -> dict:
        """Stop the one server unit that was started outside the hub (after the page's confirmation); every refusal is a 409 sentence."""
        return self._models().stop_outside(backend, pid)

    def a_copy_model_local(self, model_id=None, step=None, location=None) -> dict:
        """Start the copy of ONE GR00T model step to a configured internal location (a click on the page; never automatic)."""
        return self._models().copy_start(model_id, step, location)

    def a_cancel_model_copy(self) -> dict:
        return self._models().copy_cancel()

    def a_remove_model_copy(self, model_id=None, step=None, location=None) -> dict:
        return self._models().copy_remove(model_id, step, location)

    def a_inspect_model_archive(self, inbox=None, name=None) -> dict:
        return self.imports.inspect(inbox, name)

    def a_import_model(self, inbox=None, name=None, id=None, runs_like="", instruction="", local_copy=None, image_fit=None) -> dict:
        return self.imports.import_model(inbox, name, id, runs_like, instruction, local_copy, image_fit)

    def a_set_model_image_fit(self, model_id=None, value=None) -> dict:
        return self.imports.set_image_fit(model_id, value)

    def a_setup_model_runs(self, id=None, runs_like="", instruction="") -> dict:
        return self.imports.setup_runs(id, runs_like, instruction)
