"""SSRF protection for user-supplied URLs."""
import ipaddress
import socket
from urllib.parse import urlparse


class UnsafeURL(ValueError):
    pass


BLOCKED_HOSTNAMES = {"localhost", "metadata.google.internal", "host.docker.internal"}


def _is_blocked_ip(ip: ipaddress._BaseAddress) -> bool:
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_url(url: str, resolve: bool = True) -> str:
    """Return the normalised URL or raise UnsafeURL. Only public http(s) destinations pass."""
    if not url or len(url) > 2048:
        raise UnsafeURL("URL is empty or too long.")
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise UnsafeURL("Only http and https URLs are allowed.")
    if parsed.username or parsed.password:
        raise UnsafeURL("URLs with embedded credentials are not allowed.")
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host:
        raise UnsafeURL("URL has no host.")
    if host in BLOCKED_HOSTNAMES or host.endswith((".local", ".internal", ".localhost")):
        raise UnsafeURL("Internal hostnames are not allowed.")

    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if _is_blocked_ip(literal):
            raise UnsafeURL("Private or reserved IP addresses are not allowed.")
        return parsed.geturl()

    if resolve:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
        except socket.gaierror as exc:
            raise UnsafeURL("Hostname could not be resolved.") from exc
        for info in infos:
            if _is_blocked_ip(ipaddress.ip_address(info[4][0])):
                raise UnsafeURL("Hostname resolves to a private or reserved address.")
    return parsed.geturl()
