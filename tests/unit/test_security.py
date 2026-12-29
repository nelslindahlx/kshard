"""Unit tests for kshard security, identifier, URL loopback, and tar containment guards."""

from __future__ import annotations

import tarfile
from pathlib import Path

import pytest

from kshard._security import (
    ensure_within_base,
    validate_endpoint_url,
    validate_node_id,
    validate_semver,
    validate_sha256_digest,
    validate_shard_id,
    validate_tar_member,
)


def test_ensure_within_base_allows_nested_and_blocks_escape(tmp_path: Path) -> None:
    child = ensure_within_base(tmp_path / "shards" / "demo.kshard", tmp_path)
    assert child.is_relative_to(tmp_path.resolve())

    with pytest.raises(ValueError, match="Path traversal blocked"):
        ensure_within_base(tmp_path / ".." / "escaped", tmp_path)


def test_validate_endpoint_url_loopback_policy() -> None:
    assert validate_endpoint_url("http://localhost:11434/v1") == "http://localhost:11434/v1"
    assert validate_endpoint_url("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000/v1"
    assert validate_endpoint_url("http://[::1]:11434/v1") == "http://[::1]:11434/v1"

    with pytest.raises(ValueError, match="Non-loopback endpoint"):
        validate_endpoint_url("https://api.openai.com/v1")

    assert (
        validate_endpoint_url("https://api.example.com/v1", allow_remote=True)
        == "https://api.example.com/v1"
    )

    with pytest.raises(ValueError, match="http or https scheme"):
        validate_endpoint_url("ftp://localhost/v1")

    with pytest.raises(ValueError, match="missing a hostname"):
        validate_endpoint_url("http:///v1")


def test_identifier_semver_and_digest_validators() -> None:
    assert validate_shard_id("systems.linux-ebpf") == "systems.linux-ebpf"
    with pytest.raises(ValueError, match="Invalid shard_id"):
        validate_shard_id("Systems/Bad")

    assert validate_node_id("ebpf_verifier") == "ebpf_verifier"
    assert validate_node_id("xdp") == "xdp"
    with pytest.raises(ValueError, match="Invalid node id"):
        validate_node_id("EBPF_Verifier")
    with pytest.raises(ValueError, match="Invalid node id"):
        validate_node_id("123_bad")

    assert validate_semver("1.0.0") == "1.0.0"
    assert validate_semver("0.1.0-alpha.1") == "0.1.0-alpha.1"
    with pytest.raises(ValueError, match="Invalid semantic version"):
        validate_semver("v1.0")

    good_digest = "sha256:" + "a" * 64
    assert validate_sha256_digest(good_digest) == good_digest
    with pytest.raises(ValueError, match="Invalid SHA-256 digest"):
        validate_sha256_digest("sha256:NOTHEX")


def test_validate_tar_member_blocks_zip_slip_and_links(tmp_path: Path) -> None:
    good = tarfile.TarInfo(name="manifest.json")
    good.type = tarfile.REGTYPE
    assert validate_tar_member(good, tmp_path) == (tmp_path / "manifest.json").resolve()

    traversal = tarfile.TarInfo(name="../evil.txt")
    traversal.type = tarfile.REGTYPE
    with pytest.raises(ValueError, match="parent traversal"):
        validate_tar_member(traversal, tmp_path)

    absolute = tarfile.TarInfo(name="/etc/passwd")
    absolute.type = tarfile.REGTYPE
    with pytest.raises(ValueError, match="absolute or empty"):
        validate_tar_member(absolute, tmp_path)

    symlink = tarfile.TarInfo(name="manifest.json")
    symlink.type = tarfile.SYMTYPE
    with pytest.raises(ValueError, match="non-regular archive entry"):
        validate_tar_member(symlink, tmp_path)
