import csv
import json
from pathlib import Path

import pytest

from eval import listening


def test_plan_is_reproducible_and_covers_every_condition_once():
    a = listening.plan_trials(["x", "y"], seeds=[1, 2, 3], temperatures=[0.8, 1.2], shuffle_seed=5)
    b = listening.plan_trials(["x", "y"], seeds=[1, 2, 3], temperatures=[0.8, 1.2], shuffle_seed=5)
    assert a == b
    conditions = {(t.clip, t.seed, t.variant_index) for t in a}
    assert len(a) == len(conditions) == 2 * 3 * 2
    assert [t.trial_id for t in a] == [f"t{i:02d}" for i in range(1, 13)]
    assert {t.temperature for t in a if t.variant_index == 1} == {1.2}


def test_plan_hides_the_arm_behind_a_random_side():
    trials = listening.plan_trials(["x", "y", "z"], seeds=[1, 2, 3, 4], temperatures=[1.0], shuffle_seed=0)
    sides = [t.a_arm for t in trials]
    assert set(sides) == set(listening.ARMS)  # both arms appear as "A" at some point
    assert listening.plan_trials(["x", "y", "z"], [1, 2, 3, 4], [1.0], shuffle_seed=1) != trials


def test_plan_rejects_duplicate_clip_names():
    with pytest.raises(ValueError, match="unique"):
        listening.plan_trials(["x", "x"], seeds=[1], temperatures=[1.0], shuffle_seed=0)


def test_sign_test_matches_known_binomial_values():
    assert listening.sign_test_p(5, 10) == pytest.approx(1.0)
    assert listening.sign_test_p(9, 10) == pytest.approx(22 / 1024)
    assert listening.sign_test_p(0, 6) == pytest.approx(2 / 64)
    assert listening.sign_test_p(0, 0) == 1.0


def test_parse_ratings_accepts_blank_and_rejects_typos():
    text = "trial,preferred,notes\nt01,a,\nt02, same ,meh\nt03,,\n"
    assert listening.parse_ratings(text) == {"t01": "A", "t02": "same"}
    with pytest.raises(ValueError, match="t09"):
        listening.parse_ratings("trial,preferred,notes\nt09,maybe,\n")


def _trials():
    return [
        listening.Trial("t01", "x", 1, 0.8, 0, a_arm="basic_pitch"),
        listening.Trial("t02", "x", 2, 0.8, 0, a_arm="fallback"),
        listening.Trial("t03", "y", 1, 0.8, 0, a_arm="fallback"),
        listening.Trial("t04", "y", 2, 0.8, 0, a_arm="basic_pitch"),
    ]


def test_score_unblinds_sides_and_excludes_ties_from_the_test():
    ratings = {"t01": "A", "t02": "A", "t03": "same"}  # t04 unrated
    s = listening.score(_trials(), ratings, identical_trials=set())
    assert s["wins"] == {"basic_pitch": 1, "fallback": 1}
    assert s["same"] == 1 and s["unrated"] == 1
    assert s["p_value"] == pytest.approx(1.0)


def test_score_reports_identical_pairs_as_a_control():
    s = listening.score(_trials(), {"t01": "B", "t02": "same"}, identical_trials={"t01", "t02"})
    assert s["identical"] == {"pairs": 2, "rated_same": 1, "rated_different": 1}


class Fakes:
    """Stand-ins for Basic Pitch, the model and FluidSynth, recording every call."""

    def __init__(self, identical_clip=None):
        self.generate_calls = []
        self.identical_clip = identical_clip

    def transcribe(self, audio, arm):
        return [{"start": 0.0, "end": 0.5, "pitch": 60 if arm == "basic_pitch" else 62, "velocity": 90}]

    def generate(self, audio, notes, seed, temperatures):
        self.generate_calls.append((audio, notes[0]["pitch"], seed, tuple(temperatures)))
        same = audio == self.identical_clip
        return [f"{notes[0]['pitch'] if not same else 0}-{seed}-{t}".encode() for t in temperatures]

    def render(self, midi, wav_path):
        wav_path.write_bytes(b"RIFF" + midi)


def test_build_session_keeps_the_key_out_of_the_listening_folder(tmp_path):
    fakes = Fakes(identical_clip=b"clip-y")
    listening.build_session(
        {"x": b"clip-x", "y": b"clip-y"}, seeds=[7, 8], temperatures=[0.8, 1.2], out_dir=tmp_path,
        shuffle_seed=3, transcribe=fakes.transcribe, generate=fakes.generate, render=fakes.render,
        environment={"note": "test"},
    )
    listen = sorted(p.name for p in (tmp_path / "listen").iterdir())
    assert len(listen) == 2 * 2 * 2 * 2 * 2  # clips x seeds x temps x sides x (wav, mid)
    assert not any(arm in name for name in listen for arm in listening.ARMS)
    assert not any(clip in name.split("_")[0] for name in listen for clip in ("x", "y"))

    with open(tmp_path / "ratings.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["trial"] for r in rows] == [f"t{i:02d}" for i in range(1, 9)]
    assert all(r["preferred"] == "" for r in rows)

    key = json.loads((tmp_path / "key" / "answer_key.json").read_text())
    assert key["environment"] == {"note": "test"}
    assert key["clips"]["x"]["notes"] == {"basic_pitch": 1, "fallback": 1}
    assert {t["trial_id"] for t in key["trials"] if t["identical"]} == {
        t["trial_id"] for t in key["trials"] if t["clip"] == "y"
    }


def test_build_session_gives_both_arms_the_same_seed_and_temperatures(tmp_path):
    fakes = Fakes()
    listening.build_session(
        {"x": b"clip-x"}, seeds=[7, 8], temperatures=[0.8, 1.2], out_dir=tmp_path, shuffle_seed=0,
        transcribe=fakes.transcribe, generate=fakes.generate, render=fakes.render, environment={},
    )
    by_seed = {}
    for audio, pitch, seed, temps in fakes.generate_calls:
        by_seed.setdefault(seed, set()).add((audio, temps, pitch))
    assert by_seed == {
        7: {(b"clip-x", (0.8, 1.2), 60), (b"clip-x", (0.8, 1.2), 62)},
        8: {(b"clip-x", (0.8, 1.2), 60), (b"clip-x", (0.8, 1.2), 62)},
    }


def test_each_side_plays_the_arm_the_key_says(tmp_path):
    fakes = Fakes()
    listening.build_session(
        {"x": b"clip-x"}, seeds=[7], temperatures=[0.8, 1.2], out_dir=tmp_path, shuffle_seed=0,
        transcribe=fakes.transcribe, generate=fakes.generate, render=fakes.render, environment={},
    )
    key = json.loads((tmp_path / "key" / "answer_key.json").read_text())
    for t in key["trials"]:
        a_midi = (tmp_path / "listen" / f"{t['trial_id']}_A.mid").read_bytes()
        expected_pitch = "60" if t["a_arm"] == "basic_pitch" else "62"
        assert a_midi == f"{expected_pitch}-{t['seed']}-{t['temperature']}".encode()


def test_refuses_to_overwrite_a_session_with_ratings(tmp_path):
    (tmp_path / "ratings.csv").write_text("trial,preferred,notes\nt01,A,\n")
    fakes = Fakes()
    with pytest.raises(FileExistsError):
        listening.build_session(
            {"x": b"clip-x"}, seeds=[7], temperatures=[1.0], out_dir=tmp_path, shuffle_seed=0,
            transcribe=fakes.transcribe, generate=fakes.generate, render=fakes.render, environment={},
        )


def test_score_session_reads_files_written_by_build_session(tmp_path):
    fakes = Fakes()
    listening.build_session(
        {"x": b"clip-x"}, seeds=[7, 8], temperatures=[1.0], out_dir=tmp_path, shuffle_seed=0,
        transcribe=fakes.transcribe, generate=fakes.generate, render=fakes.render, environment={},
    )
    key = json.loads((tmp_path / "key" / "answer_key.json").read_text())
    # Always pick the side that holds the Basic Pitch variant.
    lines = ["trial,preferred,notes"] + [
        f"{t['trial_id']},{'A' if t['a_arm'] == 'basic_pitch' else 'B'}," for t in key["trials"]
    ]
    (tmp_path / "ratings.csv").write_text("\n".join(lines) + "\n")
    s = listening.score_session(Path(tmp_path))
    assert s["wins"] == {"basic_pitch": 2, "fallback": 0}
