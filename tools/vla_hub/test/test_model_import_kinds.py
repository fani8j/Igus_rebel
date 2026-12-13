"""Add a model for other kinds of model (LeRobot / ACT, DiT) and zip archives: the pure functions of vla_hub/model_import.py (no server)."""
import json
import os
import stat
import subprocess
import sys
import warnings
import zipfile
from pathlib import Path

import pytest

from import_fixtures import make_archive
from kind_fixtures import ACT_CONFIG, act_files, dit_files, write_tar, write_zip
from vla_hub import model_import as mi

TOOL = Path(__file__).resolve().parents[1]
REAL_ZIP = Path.home() / "Downloads" / "thor_act.zip"


def zi(name, *, flag=0, mode=None, size=10, comp=10, is_dir=False):
    i = zipfile.ZipInfo(name + ("/" if is_dir and not name.endswith("/") else ""))
    i.flag_bits, i.file_size, i.compress_size = flag, size, comp
    if mode is not None:
        i.external_attr = mode << 16
    return i


# ------------------------------------------------------------------------------------------------------------ zip safety
@pytest.mark.parametrize("infos,limits,word", [
    ([zi("a/enc.bin", flag=1)], {}, "encrypted"),
    ([zi("a/link", mode=stat.S_IFLNK | 0o777)], {}, "symbolic link"),
    ([zi("a/dev", mode=stat.S_IFCHR | 0o600)], {}, "not accepted"),
    ([zi("a/../../etc/x")], {}, "'..'"),
    ([zi("/etc/passwd")], {}, "absolute"),
    ([zi("C:/x/y")], {}, "absolute"),
    ([zi("a\\b.txt")], {}, "backslash"),
    ([zi("a/x"), zi("a/x")], {}, "twice"),
    ([zi("a/x"), zi("./a/x")], {}, "twice"),
    ([zi("a/bomb", size=50 * 10 ** 6, comp=10 ** 5)], {}, "zip bomb"),
    ([zi("a/big", size=500, comp=400)], {"max_member": 100}, "too big"),
    ([zi("a/one", size=60, comp=60), zi("a/two", size=60, comp=60)], {"max_total": 100}, "add up"),
])
def test_zip_problems_refuses(infos, limits, word):
    out = mi.zip_problems(infos, **limits)
    assert out and any(word in p for p in out), out


def test_zip_problems_accepts_a_normal_listing():
    infos = [zi("top", is_dir=True, mode=stat.S_IFDIR | 0o755, size=0, comp=0), zi("top/a.json", mode=stat.S_IFREG | 0o644), zi("top/w.bin", size=20 * 10 ** 6, comp=15 * 10 ** 6),
             zi("top/nomode.txt")]
    assert mi.zip_problems(infos) == []


def test_ratio_guard_only_looks_at_members_above_10_mb():
    assert mi.zip_problems([zi("a/small_but_dense", size=9 * 10 ** 6, comp=1)]) == []
    assert mi.zip_problems([zi("a/dense", size=11 * 10 ** 6, comp=1)])


def test_inspect_refuses_a_real_zip_with_a_symlink_dotdot_and_a_bomb(tmp_path):
    warnings.simplefilter("ignore")
    link = zipfile.ZipInfo("m/model_x/link")
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    p = write_zip(tmp_path / "a.zip", act_files("m"), extra=[(link, b"/etc/passwd")])
    r = mi.inspect_archive(p)
    assert r["ok"] is False and "symbolic link" in " ".join(r["problems"]) and r["extra_files"] == []
    p = write_zip(tmp_path / "b.zip", act_files("m"), extra=[(zipfile.ZipInfo("../evil.txt"), b"x")])
    assert "'..'" in " ".join(mi.inspect_archive(p)["problems"])
    zeros = zipfile.ZipInfo("m/zeros.bin")
    zeros.compress_type = zipfile.ZIP_DEFLATED
    p = write_zip(tmp_path / "c.zip", act_files("m"), extra=[(zeros, b"\x00" * (12 * 1024 * 1024))])
    r = mi.inspect_archive(p)
    assert r["ok"] is False and "zip bomb" in " ".join(r["problems"])
    p = write_zip(tmp_path / "d.zip", act_files("m"), extra=[(zipfile.ZipInfo("m/README.txt"), b"again")])
    assert "twice" in " ".join(mi.inspect_archive(p)["problems"])


def test_inspect_says_so_when_it_is_not_a_zip(tmp_path):
    (tmp_path / "x.zip").write_bytes(b"this is no zip")
    r = mi.inspect_archive(tmp_path / "x.zip")
    assert r["ok"] is False and "zip" in r["problems"][0]


def test_list_inbox_lists_zip_files(tmp_path):
    (tmp_path / "thor_act.zip").write_bytes(b"x")
    (tmp_path / "other.rar").write_bytes(b"x")
    assert [f["name"] for f in mi.list_inbox([str(tmp_path)])[0]["files"]] == ["thor_act.zip"]
    assert mi.suggest_id("thor_act.zip") == "thor_act"


# -------------------------------------------------------------------------------------------------------------- detection
def _check_act(r):
    assert r["ok"], r["problems"]
    assert (r["kind"], r["policy_type"]) == ("lerobot", "act") and r["signature"] is None
    assert [f["name"] for f in r["model_folders"]] == ["model_040k", "model_100k"]
    assert r["member_prefixes"] == ["thor_act/model_040k/", "thor_act/model_100k/"]
    info = r["info"]
    assert [(c["name"], c["shape"]) for c in info["cameras"]] == [("head", [3, 480, 640]), ("wrist_right", [3, 480, 640]), ("knife_left", [3, 480, 640])]
    assert (info["state_size"], info["action_size"], info["chunk_size"], info["n_action_steps"]) == (14, 14, 100, 100)
    assert (info["train_steps"], info["batch_size"], info["dataset_repo_id"], info["dataset_name"], info["image_transforms"]) == (100000, 8, "local/thor_all", "thor_all", True)
    assert (info["fps"], info["robot_type"]) == (30, "igus_rebel_dual_arm_real") and len(info["state_names"]) == 14
    names = {e["name"] for e in r["extra_files"]}
    assert names == {"thor_act/README.txt", "thor_act/model_info.json", "thor_act/run_act_inference.py"}          # nothing from the model folders
    assert r["total_bytes"] == sum(f["size_bytes"] for f in r["model_folders"]) and r["expect_files"] == 8
    assert r["script"]["included"] is False
    assert r["folder_map"] == [["thor_act/model_040k", "model_040k"], ["thor_act/model_100k", "model_100k"]]
    json.dumps(mi.public_view(r))


@pytest.mark.parametrize("maker", ["zip", "tar", "tgz"])
def test_lerobot_archive_with_two_steps(tmp_path, maker):
    files = act_files()
    p = {"zip": lambda: write_zip(tmp_path / "thor_act.zip", files), "tar": lambda: write_tar(tmp_path / "thor_act.tar", files),
         "tgz": lambda: write_tar(tmp_path / "thor_act.tar.gz", files, gz=True)}[maker]()
    _check_act(mi.inspect_archive(p))


def test_dit_archive(tmp_path):
    for p in (write_zip(tmp_path / "d.zip", dit_files()), write_tar(tmp_path / "d.tar", dit_files())):
        r = mi.inspect_archive(p)
        assert r["ok"], r["problems"]
        assert (r["kind"], r["policy_type"]) == ("dit", "dit")
        assert [f["name"] for f in r["model_folders"]] == ["full"] and r["model_folders"][0]["files"] == 4          # args.json, one .pt, two assets
        info = r["info"]
        assert [c["name"] for c in info["cameras"]] == ["head", "wrist_left", "wrist_right"]
        assert info["args"]["horizon"] == 16 and info["args"]["cameras"] == "head,wrist_left,wrist_right" and "lr" not in info["args"] and "urdf" not in info["args"]
        assert (info["dataset_name"], info["train_steps"], info["batch_size"], info["chunk_size"]) == ("wp_fast_3cams", 30000, 64, 16)


def test_dit_needs_exactly_one_pt_file(tmp_path):
    r = mi.inspect_archive(write_zip(tmp_path / "d.zip", dit_files(pts=2)))
    assert r["ok"] is False and "Accepted:" in " ".join(r["problems"])


def test_mixed_archive_is_refused(tmp_path):
    files = {**act_files(), **{f"mixed/{k}": v for k, v in dit_files(top="x").items()}}
    r = mi.inspect_archive(write_zip(tmp_path / "m.zip", files))
    assert r["ok"] is False and "different kinds" in " ".join(r["problems"]) and "lerobot" in r["problems"][0] and "dit" in r["problems"][0]
    # GR00T next to ACT
    p = make_archive(tmp_path / "g.tar", top="g")
    import tarfile, io
    with tarfile.open(p, "a") as tf:
        for n, d in act_files("g_act").items():
            ti = tarfile.TarInfo(n)
            ti.size = len(d)
            tf.addfile(ti, io.BytesIO(d))
    r = mi.inspect_archive(p)
    assert r["ok"] is False and "different kinds" in " ".join(r["problems"])


@pytest.mark.parametrize("files", [{"x/readme.txt": b"hello"}, {"x/m/config.json": b"{}", "x/m/model.safetensors": b"1"}, {"x/m/config.json": b'{"type": 5}', "x/m/model.safetensors": b"1"},
                                   {"x/m/model.safetensors": b"1"}])
def test_unknown_layout_is_refused_and_names_the_three_layouts(tmp_path, files):
    r = mi.inspect_archive(write_zip(tmp_path / "u.zip", files))
    text = " ".join(r["problems"])
    assert r["ok"] is False and "GR00T" in text and "LeRobot" in text and "DiT" in text
    r = mi.inspect_archive(write_tar(tmp_path / "u.tar", files))
    assert r["ok"] is False and "DiT" in " ".join(r["problems"])


def test_a_groot_zip_is_read_like_the_groot_tar(tmp_path):
    t = mi.inspect_archive(make_archive(tmp_path / "g.tar", top="whatever"))
    with zipfile.ZipFile(tmp_path / "g.zip", "w", zipfile.ZIP_DEFLATED) as zf, __import__("tarfile").open(tmp_path / "g.tar") as tf:
        for m in tf:
            if m.isreg():
                zf.writestr(m.name, tf.extractfile(m).read())
    z = mi.inspect_archive(tmp_path / "g.zip")
    assert z["ok"] and z["kind"] == t["kind"] == "groot"
    for k in ("checkpoints", "total_bytes", "arm", "variant", "video_keys", "signature", "extra_files", "script", "top", "member_prefixes", "expect_files"):
        assert z[k] == t[k], k


def test_two_model_folders_with_the_same_name_are_refused(tmp_path):
    files = {**act_files("a", steps=("model_x",), readme=False), **act_files("b", steps=("model_x",), readme=False)}
    r = mi.inspect_archive(write_zip(tmp_path / "s.zip", files))
    assert r["ok"] is False and "model_x" in " ".join(r["problems"])


def test_a_model_folder_name_is_made_safe(tmp_path):
    r = mi.inspect_archive(write_zip(tmp_path / "s.zip", act_files("t", steps=("model 100k (best)",), readme=False)))
    assert r["ok"] and r["model_folders"][0]["name"] == "model_100k_best_"


# --------------------------------------------------------------------------------------------- the real file, listing only
@pytest.mark.skipif(not REAL_ZIP.is_file(), reason="thor_act.zip is not in ~/Downloads")
def test_the_real_thor_act_zip_is_recognised_without_extracting_it():
    r = mi.inspect_archive(REAL_ZIP)
    assert r["ok"], r["problems"]
    assert r["kind"] == "lerobot" and r["policy_type"] == "act" and len(r["model_folders"]) == 2
    assert len(r["info"]["cameras"]) == 3 and r["info"]["state_size"] == 14 and r["info"]["action_size"] == 14
    assert r["info"]["fps"] == 30 and r["info"]["dataset_name"] == "thor_all"
    assert {f["name"] for f in r["model_folders"]} == {"model_040k", "model_100k"}
    assert {e["name"] for e in r["extra_files"]} == {"thor_act/README.txt", "thor_act/model_info.json", "thor_act/run_act_inference.py"}
    assert r["total_bytes"] > 400 * 10 ** 6


# ------------------------------------------------------------------------------------------------------- the child
def _extract(archive, tmp_path, folders, total, files, name="m1"):
    final = tmp_path / "home" / name
    (tmp_path / "home").mkdir(exist_ok=True)
    tmp = tmp_path / "home" / f".import-{name}-1"
    extras = tmp_path / "extras"
    cmd = [sys.executable, "-m", "vla_hub.model_import", "extract", "--archive", str(archive), "--tmp", str(tmp), "--final", str(final), "--extras", str(extras),
           "--total", str(total), "--files", str(files)]
    for src, dst in folders:
        cmd += ["--folder", f"{src}={dst}"]
    return subprocess.run(cmd, cwd=TOOL, capture_output=True, text=True, timeout=60), final, extras


@pytest.mark.parametrize("maker", ["zip", "tar"])
def test_the_child_puts_each_model_folder_under_the_new_name(tmp_path, maker):
    files = act_files()
    p = write_zip(tmp_path / "a.zip", files) if maker == "zip" else write_tar(tmp_path / "a.tar", files)
    r = mi.inspect_archive(p)
    cp, final, extras = _extract(p, tmp_path, r["folder_map"], r["total_bytes"], r["expect_files"])
    assert cp.returncode == 0 and "DONE" in cp.stdout, cp.stdout + cp.stderr
    assert sorted(os.listdir(final)) == ["model_040k", "model_100k"]
    assert (final / "model_100k" / "model.safetensors").read_bytes() == b"W" * 5000
    assert oct(os.stat(final / "model_100k" / "model.safetensors").st_mode & 0o777) == "0o644"
    assert sorted(os.listdir(extras)) == ["README.txt", "model_info.json", "run_act_inference.py"]
    assert not any(os.access(extras / n, os.X_OK) for n in os.listdir(extras))                  # data only: never executable
    assert not [n for n in os.listdir(final.parent) if n.startswith(".import-")]


def test_the_child_refuses_a_bad_zip_and_writes_nothing(tmp_path):
    p = write_zip(tmp_path / "a.zip", act_files("m"), extra=[(zipfile.ZipInfo("../evil"), b"x")])
    cp, final, _ = _extract(p, tmp_path, [("m/model_100k", "model_100k")], 10, 1)
    assert cp.returncode != 0 and "ERROR" in cp.stdout and not final.exists()


def test_the_child_notices_a_damaged_zip_member(tmp_path):
    p = write_zip(tmp_path / "a.zip", act_files("m", readme=False))
    raw = bytearray(p.read_bytes())
    with zipfile.ZipFile(p) as zf:
        info = zf.getinfo("m/model_100k/model.safetensors")
        off = info.header_offset + 30 + len(info.filename) + len(info.extra)
    raw[off + 2] ^= 0xFF
    p.write_bytes(bytes(raw))
    r = {"folder_map": [["m/model_100k", "model_100k"]]}
    cp, final, _ = _extract(p, tmp_path, r["folder_map"], 10 ** 6, 3)
    assert cp.returncode != 0 and "ERROR" in cp.stdout and not final.exists()
