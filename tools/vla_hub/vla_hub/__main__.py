"""``python3 -m vla_hub [--port 8097] [--config FILE] [--no-open] [--lan IFACE_OR_ADDR]``: the vla_hub web server (127.0.0.1 only; opt-in LAN access)."""
import argparse
import asyncio
import logging
import os
import signal
import socket
import sys
import threading
import webbrowser

DEFAULT_PORT = 8097


def url_file_path() -> str:
    """~/.cache/vla_hub/url (override with $VLA_HUB_URL_FILE, e.g. for a second instance that must not replace it)."""
    return os.path.expanduser(os.environ.get("VLA_HUB_URL_FILE") or "~/.cache/vla_hub/url")


def token_file_path() -> str:
    """The kept access token: ``$VLA_HUB_TOKEN_FILE``, else ``token`` next to the url file (so a test hub with its own
    $VLA_HUB_URL_FILE never touches the operator's)."""
    return os.path.expanduser(os.environ.get("VLA_HUB_TOKEN_FILE") or os.path.join(os.path.dirname(url_file_path()), "token"))


def lan_url_file_path() -> str:
    """``url_lan`` next to the url file (same folder, so a test hub with its own $VLA_HUB_URL_FILE stays apart)."""
    return os.path.join(os.path.dirname(url_file_path()), "url_lan")


def write_url_file(url: str, path: str = None) -> str:
    """Directory 0700, file 0600; the cutting UI reads this later to link here."""
    path = path or url_file_path()
    d = os.path.dirname(path)
    os.makedirs(d, mode=0o700, exist_ok=True)
    os.chmod(d, 0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, (url + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    return path


def remove_url_file(url: str, path: str = None) -> None:
    """Remove the file only if it still holds OUR url (another instance may have replaced it)."""
    path = path or url_file_path()
    try:
        with open(path, "r", encoding="utf-8") as f:
            if f.read().strip() != url:
                return
        os.remove(path)
    except OSError:
        pass


def port_is_free(port: int, lan_addr: str = None) -> bool:
    """True when the port can be bound on 127.0.0.1 and, with ``lan_addr``, on that address too."""
    for addr in ("127.0.0.1",) + ((lan_addr,) if lan_addr else ()):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((addr, port))
        except OSError:
            return False
        finally:
            s.close()
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python3 -m vla_hub", description=__doc__.strip().split("\n")[0])
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP port on 127.0.0.1 (default %(default)s)")
    ap.add_argument("--config", help="config YAML (default: $VLA_HUB_CONFIG or config/vla_hub.yaml)")
    ap.add_argument("--lan", metavar="IFACE_OR_ADDR", default=os.environ.get("VLA_HUB_LAN") or None,
                    help="opt-in: also listen on this interface's (or private) IPv4 address, e.g. wlo1 or 192.168.50.46; only 127.0.0.1 and its "
                         "subnet may connect; plain HTTP (default: $VLA_HUB_LAN, else off)")
    ap.add_argument("--lan-net", metavar="CIDR", help="with --lan: the client network allowed (default: the interface's subnet, /24 for an address)")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--new-token", action="store_true", help="make a new access token and keep it (the old address stops working)")
    g.add_argument("--per-run-token", action="store_true", help="a new token for this run only; nothing is read or written")
    a = ap.parse_args(argv)
    if not 1 <= a.port <= 65535:
        ap.error("--port must be 1..65535")

    lan_addr, lan_net = None, None
    if a.lan:
        from .lan import LanError, resolve_lan
        try:
            lan_addr, lan_net = resolve_lan(a.lan, a.lan_net)
        except LanError as e:
            print(f"vla_hub: {e}", file=sys.stderr)
            return 2
    elif a.lan_net:
        ap.error("--lan-net needs --lan")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("vla_hub")
    if not port_is_free(a.port, lan_addr):
        print(f"vla_hub: port {a.port} on 127.0.0.1{' or ' + lan_addr if lan_addr else ''} is already in use (another vla_hub running?). "
              f"Choose another with --port N, or stop the process that holds it.", file=sys.stderr)
        return 2

    from .auth import Auth, load_or_create_token
    from .catalog import Catalog
    from .config import load_config
    from .server import Context, make_app, run_shutdown, shutdown_steps

    cfg = load_config(a.config)
    catalog = Catalog(cfg)
    lan_kw = {"lan_addr": lan_addr, "lan_net": lan_net}
    auth = Auth(a.port, **lan_kw) if a.per_run_token else Auth(a.port, token=load_or_create_token(token_file_path(), new=a.new_token), **lan_kw)
    ctx = Context(catalog, auth)
    url = auth.url()
    lan_url = auth.lan_url()
    stop_requested = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):        # a signal during start-up still ends in the clean path
        signal.signal(sig, lambda *_: stop_requested.set())
    url_written = False
    lan_written = [False]

    async def serve():
        nonlocal url_written
        app = make_app(ctx)
        servers = []
        for addr in ("127.0.0.1",) + ((lan_addr,) if lan_addr else ()):
            try:
                servers.append(app.listen(a.port, address=addr))
            except OSError as e:
                print(f"vla_hub: cannot listen on {addr}:{a.port}: {e}", file=sys.stderr)
                for sv in servers:
                    sv.stop()
                return 2
        stopped = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            loop.add_signal_handler(sig, stopped.set)
        if stop_requested.is_set():
            stopped.set()
        try:
            write_url_file(url)
            url_written = True
        except OSError as e:
            log.warning("could not write %s: %s", url_file_path(), e)
        if lan_url:
            try:
                write_url_file(lan_url, lan_url_file_path())
                lan_written[0] = True
            except OSError as e:
                log.warning("could not write %s: %s", lan_url_file_path(), e)
        print(f"vla_hub: {url}", flush=True)
        if lan_url:
            print(f"vla_hub: LAN {lan_url}", flush=True)
            log.warning("LAN access ON: listening on %s:%d for clients in %s (plain HTTP)", lan_addr, a.port, lan_net)
        log.info("listening on 127.0.0.1:%d (store %s%s)", a.port, cfg.store_dir, ", FALLBACK" if cfg.store_fallback else "")
        if not a.no_open and ctx.display_check():
            threading.Thread(target=lambda: webbrowser.open(url), daemon=True).start()
        threading.Thread(target=catalog.warm, name="vh-catalog-warm", daemon=True).start()          # the first page must not wait for the scan of the drive
        await stopped.wait()
        for sv in servers:
            sv.stop()
        return 0

    rc = 0
    try:
        rc = asyncio.run(serve()) or 0
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):       # a second signal must not cut the cleanup short
            try:
                signal.signal(sig, signal.SIG_IGN)
            except (ValueError, OSError):
                pass
        run_shutdown([("url file", lambda: remove_url_file(url))] +
                     ([("lan url file", lambda: remove_url_file(lan_url, lan_url_file_path()))] if lan_url else []) + shutdown_steps(ctx), log.info)
    return rc


if __name__ == "__main__":
    sys.exit(main())
