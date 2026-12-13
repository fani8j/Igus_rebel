"""Opt-in LAN access (2026-11-18): resolve ``--lan IFACE_OR_ADDR`` to one private IPv4 address and its subnet (stdlib only).

Only RFC1918 addresses are accepted; 0.0.0.0, ``::``, loopback, link-local and public addresses are refused.  The hub then
listens on 127.0.0.1 AND that one address, never on all interfaces.
"""
import fcntl
import ipaddress
import socket
import struct
from typing import Optional, Tuple

SIOCGIFADDR = 0x8915
SIOCGIFNETMASK = 0x891B
PRIVATE_NETS = tuple(ipaddress.ip_network(n) for n in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))


class LanError(ValueError):
    """The ``--lan`` value cannot be used (message is for the operator)."""


def _ifreq_addr(iface: str, request: int) -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        packed = struct.pack("256s", iface.encode("utf-8")[:15])
        res = fcntl.ioctl(s.fileno(), request, packed)
    finally:
        s.close()
    return socket.inet_ntoa(res[20:24])


def interface_ipv4(iface: str) -> Tuple[str, Optional[str]]:
    """(IPv4 address, netmask) of the interface; LanError when it does not exist or has no IPv4 address."""
    try:
        addr = _ifreq_addr(iface, SIOCGIFADDR)
    except OSError:
        raise LanError(f"--lan {iface}: no such interface or it has no IPv4 address") from None
    try:
        mask = _ifreq_addr(iface, SIOCGIFNETMASK)
    except OSError:
        mask = None
    return addr, mask


def is_private(addr: ipaddress.IPv4Address) -> bool:
    return any(addr in n for n in PRIVATE_NETS)


def resolve_lan(spec: str, net: Optional[str] = None, iface_lookup=interface_ipv4) -> Tuple[str, ipaddress.IPv4Network]:
    """``spec``: interface name or IPv4 address.  Returns (address, allowed client network).  The network is the interface's
    own subnet; for a plain address /24, unless ``net`` (CIDR) is given.  ``net`` must contain the address and lie inside RFC1918."""
    spec = (spec or "").strip()
    if not spec:
        raise LanError("--lan needs an interface name or a private IPv4 address")
    mask = None
    try:
        addr = ipaddress.ip_address(spec)
    except ValueError:
        addr = None
    if addr is None:
        if ":" in spec or "/" in spec:
            raise LanError(f"--lan {spec}: not an interface name or an IPv4 address")
        a, mask = iface_lookup(spec)
        addr = ipaddress.ip_address(a)
    if not isinstance(addr, ipaddress.IPv4Address):
        raise LanError(f"--lan {spec}: only IPv4 is supported")
    if addr.is_unspecified or addr.is_loopback:
        raise LanError(f"--lan {spec}: {addr} is not allowed (never all interfaces, never loopback)")
    if not is_private(addr):
        raise LanError(f"--lan {spec}: {addr} is not a private (RFC1918) address")
    try:
        if net:
            network = ipaddress.ip_network(net.strip(), strict=False)
        elif mask:
            network = ipaddress.ip_network(f"{addr}/{mask}", strict=False)
        else:
            network = ipaddress.ip_network(f"{addr}/24", strict=False)
    except ValueError:
        raise LanError(f"--lan-net {net!r}: not a valid IPv4 network") from None
    if not isinstance(network, ipaddress.IPv4Network) or addr not in network:
        raise LanError(f"--lan-net {network}: does not contain {addr}")
    if not any(network.subnet_of(p) for p in PRIVATE_NETS):
        raise LanError(f"--lan-net {network}: must lie inside a private (RFC1918) range")
    if network.prefixlen > 30:
        raise LanError(f"--lan-net {network}: too small")
    return str(addr), network
