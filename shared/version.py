"""
ProbeDiLoCo Version & Compatibility Helpers
"""

APP_VERSION = '0.2.0'
MIN_SUPPORTED_VERSION = '0.2.0'
GITHUB_REPO = 'setate/probe-diloco'
RELEASES_API = f'https://api.github.com/repos/{GITHUB_REPO}/releases/latest'
RELEASES_PAGE = f'https://github.com/{GITHUB_REPO}/releases/latest'


def parse_version(v: str) -> tuple[int, ...]:
    v = (v or '0.0.0').strip().lstrip('vV')
    parts = []
    for seg in v.split('.'):
        digits = ''.join(ch for ch in seg if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts[:3])


def is_version_allowed(client_ver: str, min_ver: str) -> bool:
    return parse_version(client_ver) >= parse_version(min_ver)
