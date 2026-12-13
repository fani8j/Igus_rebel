"""GR00T models expose ``variant: joint | eef`` taken from the CHECKPOINT's modality (never from its name); the EEF rollout configs are linked to
their models through the seed; a config of the wrong variant is reported."""
import yaml

from fixtures import build_world, make_groot_checkpoint
from vla_hub.catalog import Catalog
from vla_hub.models import groot_variant


def test_groot_variant_is_read_from_the_modality_not_the_name():
    assert groot_variant({"video": ["head"], "state": ["single_arm"], "action": ["single_arm"]}) == "joint"
    assert groot_variant({"state": ["eef_9d", "single_arm"], "action": ["eef_9d", "single_arm"]}) == "eef"
    assert groot_variant({"state": ["single_arm"], "action": ["single_arm"]}, [{"type": "EEF"}]) == "eef"
    assert groot_variant({"state": ["single_arm"], "action": ["single_arm"]}, [{"type": "NON_EEF"}]) == "joint"
    assert groot_variant({"state": ["single_arm", "EEF_pose"], "action": ["single_arm"]}) == "eef"
    assert groot_variant(None) is None and groot_variant({"state": None, "action": None}) is None and groot_variant({}) is None


def _config(tmp_world, name, eef):
    d = {"policy": {"backend": "groot"}, "server": {"expect_checkpoint_sha256": None}, "instruction": "open the box flaps",
         "ros": {"joints": [f"arm_right_joint{i}" for i in range(1, 7)], "action": "/x"},
         "model": {"fps": 15.0, "video_size": [640, 480]}, "cameras": {"head": {"topic": "/h", "expected_size": [2, 2]}, "wrist_right": {"topic": "/w", "expected_size": [2, 2]}},
         "preprocess": {"mode": "recorder_pil"}, "gates": {"max_eef_gap_cm": None}}
    if eef:
        d["model"]["eef"] = {"state_key": "eef_9d", "action_key": "eef_9d"}
        d["preprocess"] = {"mode": "opencv_fit", "fit": "crop"}
    (tmp_world.repo / "tools" / "groot_inference" / name).write_text(yaml.safe_dump(d))


def test_catalog_models_carry_the_variant_and_their_rollout_configs(tmp_path):
    w = build_world(tmp_path)
    make_groot_checkpoint(w.groot, "eefModelNotNamedEef", step=3200, eef=True)
    _config(w, "rollout_config_eef_one.yaml", True)
    _config(w, "rollout_config_joint_one.yaml", False)
    seed = yaml.safe_load(w.seed.read_text())
    seed["links"]["rollout_config_models"].update({"rollout_config_eef_one.yaml": "eefModelNotNamedEef", "rollout_config_joint_one.yaml": "modelX",
                                                    "rollout_config_eef_two.yaml": "modelX"})                    # a deliberate mismatch
    _config(w, "rollout_config_eef_two.yaml", True)
    w.seed.write_text(yaml.safe_dump(seed))
    cat = Catalog(w.config())
    models = {m["id"]: m for m in cat.list_models()}
    assert models["eefModelNotNamedEef"]["variant"] == "eef" and models["modelX"]["variant"] == "joint" and models["modelZ"]["variant"] == "joint"
    assert models["eefModelNotNamedEef"]["modality"]["state"] == ["eef_9d", "single_arm"]
    prof = {p["name"]: p for p in models["eefModelNotNamedEef"]["inference_profiles"]}["rollout_config_eef_one.yaml"]
    assert prof["variant"] == "eef" and prof["fit"] == "crop" and prof["camera_keys"] == ["head", "wrist_right"] and prof["video_size"] == [640, 480]
    jp = {p["name"]: p for p in models["modelX"]["inference_profiles"]}["rollout_config_joint_one.yaml"]
    assert jp["variant"] == "joint" and jp["fit"] is None
    warns = " ".join(cat.warnings() if callable(getattr(cat, "warnings", None)) else cat.overview().get("warnings", []))
    assert "rollout_config_eef_two.yaml is for eef checkpoints" in warns


def test_the_real_seed_links_the_two_eef_configs_to_the_two_eef_models():
    from pathlib import Path
    seed = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "catalog.seed.yaml").read_text())
    rc = seed["links"]["rollout_config_models"]
    assert rc["rollout_config_right_mocap_eef_clean.yaml"] == "mocap_right_all_flaps_10ep_eef"
    assert rc["rollout_config_right_mocap_eef_segmented.yaml"] == "mocap_right_flaps_segmented_eef"
    for m in ("mocap_right_all_flaps_10ep_eef", "mocap_right_flaps_segmented_eef"):
        assert "dataset_ids" not in seed["models"][m]                    # no dataset link is guessed
