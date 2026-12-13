"""Unit tests for fast_dpdfnet.hub.resolve_upstream_onnx."""

from pathlib import Path

import pytest

from fast_dpdfnet import hub


def test_registry_filenames_do_not_use_the_old_dpdfnet_prefix_for_baseline():
    # dpdfnet_baseline.onnx does not exist upstream; the real file is baseline.onnx.
    assert hub.MODEL_REGISTRY["baseline"] == "baseline.onnx"
    assert hub.MODEL_REGISTRY["dpdfnet_baseline"] == "baseline.onnx"


def test_resolve_upstream_onnx_downloads_the_right_filename_for_the_default_model(tmp_path, monkeypatch):
    requested_urls = []

    class FakeResponse:
        def __init__(self):
            self._sent = False

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

        def read(self, _size=-1):
            if self._sent:
                return b""
            self._sent = True
            return b"fake-onnx-bytes"

    def fake_urlopen(req, timeout=0):
        requested_urls.append(req.full_url)
        return FakeResponse()

    monkeypatch.setattr(hub.urllib.request, "urlopen", fake_urlopen)

    dest = hub.resolve_upstream_onnx("baseline", cache_dir=tmp_path)

    assert requested_urls == [f"{hub.HF_BASE_URL}/baseline.onnx"]
    assert dest == tmp_path / "baseline.onnx"


def test_resolve_upstream_onnx_returns_an_existing_local_path_unchanged(tmp_path):
    local = tmp_path / "custom.onnx"
    local.write_bytes(b"x")
    assert hub.resolve_upstream_onnx(local) == local.resolve()


def test_resolve_upstream_onnx_rejects_unknown_model_name():
    with pytest.raises(ValueError, match="Unknown model"):
        hub.resolve_upstream_onnx("not-a-real-model")
