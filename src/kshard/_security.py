"""Security, identifier, endpoint, and archive containment helpers for kshard."""

from __future__ import annotations

import ipaddress
import re
import tarfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

SHARD_ID_RE = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)*$")
NODE_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$")
SHA256_PREFIXED_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
LOOPBACK_HOSTNAMES = frozenset({"localhost"})


def ensure_within_base(target: Path, base_dir: Path) -> Path:
    """Resolve `target` and verify it stays strictly within `base_dir`."""
    resolved_base = base_dir.resolve()
    resolved_target = target.resolve()
    if not resolved_target.is_relative_to(resolved_base):
        raise ValueError(f"Path traversal blocked: {target!s} escapes base directory {base_dir!s}")
    return resolved_target


def validate_endpoint_url(url: str, *, allow_remote: bool = False) -> str:
    """Validate an HTTP(S) endpoint URL, enforcing loopback-only hosts by default."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Endpoint URL must use http or https scheme: {url!r}")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"Endpoint URL is missing a hostname: {url!r}")

    if not allow_remote:
        lowered = hostname.lower()
        is_loopback = lowered in LOOPBACK_HOSTNAMES
        if not is_loopback:
            try:
                addr = ipaddress.ip_address(lowered)
                is_loopback = addr.is_loopback
            except ValueError:
                is_loopback = False
        if not is_loopback:
            raise ValueError(
                f"Non-loopback endpoint {hostname!r} rejected by default security policy. "
                "Pass allow_remote=True / --allow-remote to opt in explicitly."
            )
    return cleaned


def validate_shard_id(shard_id: str) -> str:
    """Validate a dotted/slug `.kshard` identifier such as `systems.linux-ebpf`."""
    if not SHARD_ID_RE.fullmatch(shard_id):
        raise ValueError(f"Invalid shard_id {shard_id!r}: must match {SHARD_ID_RE.pattern}")
    return shard_id


def validate_node_id(node_id: str) -> str:
    """Validate a lowercase snake_case node identifier such as `ebpf_verifier`."""
    if not NODE_ID_RE.fullmatch(node_id):
        raise ValueError(
            f"Invalid node id {node_id!r}: must be lowercase snake_case matching {NODE_ID_RE.pattern}"
        )
    return node_id


def validate_semver(version: str) -> str:
    """Validate a Semantic Versioning string (`MAJOR.MINOR.PATCH[-prerelease]`)."""
    if not SEMVER_RE.fullmatch(version):
        raise ValueError(f"Invalid semantic version {version!r}")
    return version


def validate_sha256_digest(digest: str) -> str:
    """Validate a `sha256:<64 lowercase hex>` checksum string."""
    if not SHA256_PREFIXED_RE.fullmatch(digest):
        raise ValueError(
            f"Invalid SHA-256 digest {digest!r}: expected 'sha256:<64 lowercase hex chars>'"
        )
    return digest


def validate_tar_member(member: tarfile.TarInfo, dest_dir: Path) -> Path:
    """Validate a tarball entry against zip-slip, absolute paths, and special file types."""
    raw_name = member.name.replace("\\", "/")
    if not raw_name or raw_name.startswith("/"):
        raise ValueError(f"Unsafe archive entry with absolute or empty path: {member.name!r}")

    posix_parts = PurePosixPath(raw_name).parts
    if ".." in posix_parts:
        raise ValueError(f"Unsafe archive entry containing parent traversal: {member.name!r}")

    if not (member.isfile() or member.isdir()):
        raise ValueError(
            f"Unsafe non-regular archive entry rejected (links/devices prohibited): {member.name!r}"
        )

    candidate = dest_dir / Path(*posix_parts)
    return ensure_within_base(candidate, dest_dir)
