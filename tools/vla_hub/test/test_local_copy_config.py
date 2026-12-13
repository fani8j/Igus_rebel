"""The local_model_copies section of config/vla_hub.yaml: strict parsing, a missing section = feature off."""
from pathlib import Path

from vla_hub.config import load_config


def cfg_of(tmp_path, text):
    p = tmp_path / "c.yaml"
    p.write_text(f"store_dir: {tmp_path / 'store'}\n" + text)
    return load_config(p)


def test_missing_section_is_off(tmp_path):
    assert cfg_of(tmp_path, "").local_model_copies is None


def test_shipped_config_has_the_two_locations():
    c = load_config()
    lc = c.local_model_copies
    assert lc["min_free_after_gb"] == 10.0 and [x["key"] for x in lc["locations"]] == ["system", "ssd2"]
    assert lc["locations"][0]["path"].endswith("/.local/share/vla_hub/models") and not lc["locations"][0]["path"].startswith("~")
    assert lc["locations"][1]["requires_mount"] == "/media/farhan/FE7A74E27A7498DB" and lc["locations"][1]["label"].startswith("Second internal SSD")
    assert not [w for w in c.warnings if "local_model_copies" in w]


def test_valid_section_and_relative_path(tmp_path):
    c = cfg_of(tmp_path, "local_model_copies:\n  min_free_after_gb: 2.5\n  locations:\n    - {key: a, label: A, path: rel/dir}\n")
    assert c.local_model_copies == {"min_free_after_gb": 2.5, "locations": [{"key": "a", "label": "A", "path": str(tmp_path / "rel" / "dir"), "requires_mount": None}]}


def test_bad_entries_are_skipped_with_a_warning(tmp_path):
    c = cfg_of(tmp_path, "local_model_copies:\n  min_free_after_gb: -1\n  extra: 1\n  locations:\n    - {key: 'a b', label: A, path: /x}\n"
                         "    - {key: ok, label: OK, path: /y}\n    - {key: ok, label: Dup, path: /z}\n    - {key: n, label: '', path: /z}\n"
                         "    - {key: p, label: P}\n    - {key: m, label: M, path: /m, requires_mount: 5}\n    - notamap\n")
    assert [x["key"] for x in c.local_model_copies["locations"]] == ["ok"] and c.local_model_copies["min_free_after_gb"] == 10.0
    w = " | ".join(c.warnings)
    assert w.count("local_model_copies") >= 6 and "duplicate key" in w and "unknown key" in w


def test_wrong_types(tmp_path):
    assert cfg_of(tmp_path, "local_model_copies: nope\n").local_model_copies is None
    c = cfg_of(tmp_path, "local_model_copies:\n  locations: 5\n")
    assert c.local_model_copies["locations"] == [] and any("must be a list" in w for w in c.warnings)
