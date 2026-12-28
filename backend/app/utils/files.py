import hashlib
import re
import unicodedata


def sanitize_filename(name: str) -> str:
    """Strip path components and unsafe characters; keep a readable name."""
    name = name.replace("\\", "/").split("/")[-1]
    name = unicodedata.normalize("NFKC", name)
    name = re.sub(r"[^\w.\- ]", "_", name).strip(" .")
    name = re.sub(r"\s+", " ", name)
    return (name or "document")[:200]


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
