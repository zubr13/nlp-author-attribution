"""The feature cache packs reproducibly and is fetched only when its checksum matches."""

from __future__ import annotations

import io
import json
import tarfile

import pytest

from authorship import paths
from authorship.runs import feature_cache as fc


def make_cache(root, lang="uk", ext="stylometrix-0123456789ab", vectors=b"PAR1 vectors"):
    d = root / lang / ext
    d.mkdir(parents=True)
    (d / "extractor.json").write_text('{"extractor": "stylometrix"}')
    (d / "schema.json").write_text("[]")
    (d / "vectors.parquet").write_bytes(vectors)
    return d


def manifest_for(d, data):
    prefix = fc.member_prefix(d)
    return {
        "release": "features-test",
        "base_url": "https://example.invalid/download/",
        "assets": [
            {
                "path": f"{paths.FEATURES_DIR.relative_to(paths.ROOT).as_posix()}/{prefix}",
                "file": fc.asset_name(d),
                "bytes": len(data),
                "sha256": fc.sha256(data),
            }
        ],
    }


def test_pack_is_reproducible_and_round_trips(tmp_path):
    d = make_cache(tmp_path / "a")
    first = fc.pack(d)
    (d / "vectors.parquet").touch()  # a newer mtime must not change the archive
    assert fc.pack(d) == first
    fc.unpack(first, fc.member_prefix(d), tmp_path / "b")
    assert (tmp_path / "b" / "uk" / d.name / "vectors.parquet").read_bytes() == b"PAR1 vectors"
    assert fc.cache_dirs(tmp_path / "a") == [d]
    assert fc.asset_name(d) == f"features-uk-{d.name}.tar.gz"


def evil_archive(name: str, kind: bytes = tarfile.REGTYPE) -> bytes:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as tar:
        info = tarfile.TarInfo(name)
        info.type = kind
        if kind == tarfile.SYMTYPE:
            info.linkname = "/etc/passwd"
        tar.addfile(info, io.BytesIO(b""))
    return raw.getvalue()


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("../../outside.txt", tarfile.REGTYPE),
        ("uk/other-folder/vectors.parquet", tarfile.REGTYPE),
        ("uk/stylometrix-0123456789ab/vectors.parquet", tarfile.SYMTYPE),
    ],
)
def test_unpack_refuses_anything_else(tmp_path, name, kind):
    with pytest.raises(ValueError, match="unexpected archive contents"):
        fc.unpack(evil_archive(name, kind), "uk/stylometrix-0123456789ab", tmp_path)
    assert not any(tmp_path.rglob("*"))


def test_fetch_checks_the_checksum_and_keeps_existing_folders(tmp_path):
    d = make_cache(tmp_path / "src")
    data = fc.pack(d)
    manifest = manifest_for(d, data)
    urls = []

    def opener(url):
        urls.append(url)
        return data

    dest = tmp_path / "dest"
    assert fc.fetch(manifest, dest, opener) == [fc.member_prefix(d)]
    assert urls == ["https://example.invalid/download/" + fc.asset_name(d)]
    assert fc.fetch(manifest, dest, opener) == []  # already there
    assert fc.fetch(manifest, dest, opener, force=True) == [fc.member_prefix(d)]

    with pytest.raises(ValueError, match="checksum mismatch"):
        fc.fetch(manifest, tmp_path / "other", lambda url: data + b"x")
    assert not (tmp_path / "other").exists()


def test_download_refuses_plain_http():
    with pytest.raises(ValueError, match="non-https"):
        fc.download("http://example.invalid/x.tar.gz")


def test_build_manifest_names_the_release_and_paths(tmp_path):
    d = make_cache(tmp_path)
    data = fc.pack(d)
    manifest = fc.build_manifest("features-x", "owner/repo", [d], {d: data})
    assert manifest["base_url"] == "https://github.com/owner/repo/releases/download/features-x/"
    assert manifest["assets"][0]["path"] == f"results/features/uk/{d.name}"
    json.dumps(manifest)


def test_committed_manifest_matches_the_published_layout():
    manifest = fc.load_manifest()
    assert manifest["base_url"].startswith("https://github.com/")
    for asset in manifest["assets"]:
        lang, ext = asset["path"].split("/")[-2:]
        assert asset["file"] == f"features-{lang}-{ext}.tar.gz"
        assert len(asset["sha256"]) == 64
