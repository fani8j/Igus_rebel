import os

from vla_hub.config import load_config, DRIVE_ROOT


def test_defaults(tmp_path, monkeypatch):
    monkeypatch.delenv("VLA_HUB_CONFIG", raising=False)
    c = load_config(path=tmp_path / "missing.yaml")          # unreadable config -> defaults + warning
    assert c.datasets_roots == [f"{DRIVE_ROOT}/datasets"]
    assert c.turbovla_home.endswith("/turbovla") and c.groot_home.endswith("/groot")
    assert any("config not read" in w for w in c.warnings)


def test_yaml_override_and_relative_paths(tmp_path):
    y = tmp_path / "c.yaml"
    y.write_text("datasets_roots: [a, /abs/b]\nturbovla_home: tv\ngroot_home: ~/g\nrollout_runs_dirs: [r]\nrepo_root: /repo\n"
                 "store_dir: st\nmemo_ttl_s: 7\n")
    c = load_config(path=y)
    assert c.datasets_roots == [str(tmp_path / "a"), "/abs/b"]
    assert c.turbovla_home == str(tmp_path / "tv")
    assert c.groot_home == os.path.expanduser("~/g")
    assert c.store_dir == str(tmp_path / "st") and c.store_fallback is False
    assert c.memo_ttl_s == 7 and c.repo_root == "/repo" and c.source == str(y)


def test_env_var_selects_file(tmp_path):
    y = tmp_path / "env.yaml"
    y.write_text("groot_home: /from/env\nstore_dir: /tmp/x_store\n")
    c = load_config(env={"VLA_HUB_CONFIG": str(y)})
    assert c.groot_home == "/from/env"


def test_store_fallback_when_drive_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    y = tmp_path / "c.yaml"
    y.write_text(f"drive_root: {tmp_path}/no_such_drive\n")
    c = load_config(path=y)
    assert c.store_fallback is True
    assert c.store_dir == str(tmp_path / "home" / ".local" / "share" / "vla_hub")
    assert any("fallback" in w for w in c.warnings)


def test_default_store_on_writable_drive(tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    y = tmp_path / "c.yaml"
    y.write_text(f"drive_root: {drive}\n")
    c = load_config(path=y)
    assert c.store_dir == str(drive / "vla_hub") and c.store_fallback is False
    assert not (drive / "vla_hub").exists()                   # resolving the config creates nothing


def test_garbage_yaml_is_tolerated(tmp_path):
    y = tmp_path / "bad.yaml"
    y.write_text("- just\n- a list\n")
    c = load_config(path=y)
    assert any("not a mapping" in w for w in c.warnings)


def test_cut_ui_url_file_default_override_and_explicit_empty(tmp_path):
    assert load_config(path=tmp_path / "missing.yaml").cut_ui_url_file == "~/.cache/dual_cut_ui/url"
    y = tmp_path / "c.yaml"
    y.write_text("store_dir: st\n")
    assert load_config(path=y).cut_ui_url_file == "~/.cache/dual_cut_ui/url"
    y.write_text("store_dir: st\ncut_ui_url_file: /x/cut_url\n")
    assert load_config(path=y).cut_ui_url_file == "/x/cut_url"
    y.write_text('store_dir: st\ncut_ui_url_file: ""\n')
    assert load_config(path=y).cut_ui_url_file == ""
