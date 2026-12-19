"""URL canonicalisation for dedup / cache keys.

Shared so a URL keyed by ``https://example.com/foo`` and one written by
the model as ``https://Example.com/foo/?utm_source=x`` collapse to the
same entry. The scheme is kept: ``http`` and ``https`` stay distinct (see ``agentruntime.citations``).
"""

from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_TRACKING_PARAM_PREFIXES = ("utm_",)
_TRACKING_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "gclsrc",
        "dclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "yclid",
        "_hsenc",
        "_hsmi",
        "hsCtaTracking",
        "ref",
        "ref_src",
        "ref_url",
    }
)
_TRAILING_PUNCT = ".,;:!?)]}>\"'"


def strip_trailing_punct(url: str) -> str:
    while url and url[-1] in _TRAILING_PUNCT:
        url = url[:-1]
    return url


def canonicalize(url: str) -> str:
    """Return a canonical form suitable for dedup and cache keys.

    Trims trailing sentence punctuation, lower-cases scheme + host,
    strips tracking-only query params, drops the fragment, and
    normalizes an empty path to ``/``. Returns the original string on
    parse failure so callers never crash on garbage input.
    """
    if not url:
        return url
    url = strip_trailing_punct(url.strip())
    if not url:
        return url
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return url

    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    if not scheme or not host:
        return url
    if scheme not in ("http", "https"):
        return url

    netloc = f"[{host}]" if ":" in host else host
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{netloc}:{port}"

    path = parts.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/") or "/"

    if parts.query:
        kept = [
            (k, v)
            for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if k not in _TRACKING_PARAMS
            and not any(k.startswith(p) for p in _TRACKING_PARAM_PREFIXES)
        ]
        query = urlencode(kept, doseq=True)
    else:
        query = ""

    return urlunsplit((scheme, netloc, path, query, ""))
