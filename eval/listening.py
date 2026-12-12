"""Blind A/B listening test: does the old Mac's fallback transcription give better variants?

Until PR #55, a broken `import basic_pitch` on macOS made transcription quietly fall back
to a pyin pass over the first 60 s. This tool recreates that by running the production
transcription with Basic Pitch switched off. It generates variants from both note lists
with the same seeds and temperatures and writes them as anonymous A/B pairs. The seed and
temperature are the same in both arms; only the input notes differ.

    backend/venv/bin/python -m eval.listening make clips/*.wav --out ~/listening-1
    # listen, fill in ~/listening-1/ratings.csv (A, B or same). Don't open key/.
    backend/venv/bin/python -m eval.listening score ~/listening-1

It runs with the backend venv (it needs torch, Basic Pitch and the model weights), not
eval/.venv. Nothing here changes production behaviour: Basic Pitch is switched off only
inside a `with` block.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import csv
import hashlib
import io
import json
import math
import platform
import random
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator, Mapping, Optional, Sequence

ARMS = ("basic_pitch", "fallback")
CHOICES = {"a": "A", "b": "B", "same": "same"}
RENDER_TAIL_SEC = 1.0

NoteEvents = list[dict]
Transcribe = Callable[[bytes, str], NoteEvents]
Generate = Callable[[bytes, NoteEvents, int, Sequence[float]], list[bytes]]
Render = Callable[[bytes, Path], None]


@dataclass(frozen=True)
class Trial:
    trial_id: str
    clip: str
    seed: int
    temperature: float
    variant_index: int
    a_arm: str  # which arm plays as "A"; the other plays as "B"

    @property
    def b_arm(self) -> str:
        return ARMS[1] if self.a_arm == ARMS[0] else ARMS[0]


def plan_trials(
    clips: Sequence[str], seeds: Sequence[int], temperatures: Sequence[float], shuffle_seed: int
) -> list[Trial]:
    """One trial per (clip, seed, temperature), in shuffled order, with a random side for
    each arm. Shuffling the order stops neighbouring trials from giving away the clip,
    and the random side stops "A" from always meaning the same arm."""
    if len(set(clips)) != len(clips):
        raise ValueError("clip names must be unique")
    rng = random.Random(shuffle_seed)
    conditions = [
        (clip, seed, temp, index)
        for clip in clips
        for seed in seeds
        for index, temp in enumerate(temperatures)
    ]
    rng.shuffle(conditions)
    return [
        Trial(f"t{n:02d}", clip, seed, float(temp), index, a_arm=rng.choice(ARMS))
        for n, (clip, seed, temp, index) in enumerate(conditions, start=1)
    ]


def sign_test_p(wins: int, n: int) -> float:
    """Two-sided exact sign test: the chance of a split at least this lopsided if both
    arms were equally good. Ties are left out before calling this."""
    if n == 0:
        return 1.0
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def parse_ratings(text: str) -> dict[str, str]:
    """Read ratings.csv. A blank `preferred` means not rated yet; anything other than
    A, B or same is an error, so a typo can't be scored silently as a tie."""
    ratings: dict[str, str] = {}
    for row in csv.DictReader(io.StringIO(text)):
        raw = (row.get("preferred") or "").strip().lower()
        if not raw:
            continue
        if raw not in CHOICES:
            raise ValueError(f"{row['trial']}: preferred must be A, B or same, got {raw!r}")
        ratings[row["trial"].strip()] = CHOICES[raw]
    return ratings


def score(trials: Sequence[Trial], ratings: Mapping[str, str], identical_trials: set[str]) -> dict:
    wins = {arm: 0 for arm in ARMS}
    same = unrated = 0
    control = {"pairs": len(identical_trials), "rated_same": 0, "rated_different": 0}
    for t in trials:
        choice = ratings.get(t.trial_id)
        if choice is None:
            unrated += 1
            continue
        if t.trial_id in identical_trials:
            control["rated_same" if choice == "same" else "rated_different"] += 1
        if choice == "same":
            same += 1
        else:
            wins[t.a_arm if choice == "A" else t.b_arm] += 1
    decided = wins[ARMS[0]] + wins[ARMS[1]]
    return {
        "wins": wins,
        "same": same,
        "unrated": unrated,
        "decided": decided,
        "p_value": sign_test_p(wins[ARMS[0]], decided),
        "identical": control,
    }


def build_session(
    clips: Mapping[str, bytes],
    *,
    seeds: Sequence[int],
    temperatures: Sequence[float],
    out_dir: Path,
    shuffle_seed: int,
    transcribe: Transcribe,
    generate: Generate,
    render: Render,
    environment: Mapping[str, object],
) -> dict:
    """Write listen/tNN_{A,B}.{wav,mid}, a blank ratings.csv and key/answer_key.json."""
    out_dir = Path(out_dir)
    if (out_dir / "ratings.csv").exists() or (out_dir / "key" / "answer_key.json").exists():
        raise FileExistsError(f"{out_dir} already holds a session; pick a new --out folder")
    listen_dir, key_dir = out_dir / "listen", out_dir / "key"
    listen_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(exist_ok=True)

    trials = plan_trials(list(clips), seeds, temperatures, shuffle_seed)
    clip_info: dict[str, dict] = {}
    midi: dict[tuple[str, int, int, str], bytes] = {}
    for clip, audio in clips.items():
        notes = {arm: transcribe(audio, arm) for arm in ARMS}
        clip_info[clip] = {
            "notes": {arm: len(notes[arm]) for arm in ARMS},
            "same_notes": notes[ARMS[0]] == notes[ARMS[1]],
            "sha256": hashlib.sha256(audio).hexdigest(),
        }
        for seed in seeds:
            for arm in ARMS:
                variants = generate(audio, notes[arm], seed, temperatures)
                if len(variants) != len(temperatures):
                    raise RuntimeError(f"{clip}: expected {len(temperatures)} variants, got {len(variants)}")
                for index, data in enumerate(variants):
                    midi[(clip, seed, index, arm)] = data

    key_trials = []
    for t in trials:
        for side, arm in (("A", t.a_arm), ("B", t.b_arm)):
            data = midi[(t.clip, t.seed, t.variant_index, arm)]
            (listen_dir / f"{t.trial_id}_{side}.mid").write_bytes(data)
            render(data, listen_dir / f"{t.trial_id}_{side}.wav")
        identical = midi[(t.clip, t.seed, t.variant_index, ARMS[0])] == midi[
            (t.clip, t.seed, t.variant_index, ARMS[1])
        ]
        key_trials.append({**asdict(t), "b_arm": t.b_arm, "identical": identical})

    with open(out_dir / "ratings.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["trial", "preferred", "notes"])
        writer.writerows([t.trial_id, "", ""] for t in trials)

    key = {
        "arms": {
            "basic_pitch": "production transcription (Basic Pitch, whole clip)",
            "fallback": "same code with Basic Pitch off: pyin over the first 60 s, as on the old Mac",
        },
        "seeds": list(seeds),
        "temperatures": [float(t) for t in temperatures],
        "shuffle_seed": shuffle_seed,
        "environment": dict(environment),
        "clips": clip_info,
        "trials": key_trials,
    }
    (key_dir / "answer_key.json").write_text(json.dumps(key, indent=2) + "\n")
    return key


def score_session(out_dir: Path) -> dict:
    key = json.loads((Path(out_dir) / "key" / "answer_key.json").read_text())
    fields = {f for f in Trial.__dataclass_fields__}
    trials = [Trial(**{k: v for k, v in t.items() if k in fields}) for t in key["trials"]]
    ratings = parse_ratings((Path(out_dir) / "ratings.csv").read_text())
    unknown = set(ratings) - {t.trial_id for t in trials}
    if unknown:
        raise ValueError(f"ratings.csv has trials the key doesn't know: {sorted(unknown)}")
    identical = {t["trial_id"] for t in key["trials"] if t["identical"]}
    return score(trials, ratings, identical)


# --- Production adapters (need the backend venv) -------------------------------------


@contextlib.contextmanager
def basic_pitch_disabled() -> Iterator[None]:
    """Recreate the broken import: `_run_basic_pitch_predict` returns no notes, so the
    chunked transcription takes its pyin fallback over the first MAX_ANALYSIS_DURATION_SEC."""
    from eval import prod

    saved = prod.inf.basic_pitch_predict
    prod.inf.basic_pitch_predict = None
    try:
        yield
    finally:
        prod.inf.basic_pitch_predict = saved


def real_transcribe(audio: bytes, arm: str) -> NoteEvents:
    from eval import prod

    off = basic_pitch_disabled() if arm == "fallback" else contextlib.nullcontext()
    with off, prod._quiet():
        result = prod.inf._transcribe_and_mood_chunked(audio)
    # The app generates from the note list stored with the transcription job, which is trimmed.
    return prod.inf._trim_note_events(result["note_events"])


def real_generate(audio: bytes, notes: NoteEvents, seed: int, temperatures: Sequence[float]) -> list[bytes]:
    from eval import prod

    result = prod.inf.generate_iddm_variants(
        audio_bytes=audio,
        n_variants=len(temperatures),
        temperatures=list(temperatures),
        seed=seed,
        known_note_events=notes,
    )
    variants = sorted(result["variants"], key=lambda v: v["index"])
    return [base64.b64decode(v["midi_b64"]) for v in variants]


def real_render(midi: bytes, wav_path: Path) -> None:
    import pretty_midi

    from eval import data

    with tempfile.TemporaryDirectory() as tmp:
        midi_path = Path(tmp) / "v.mid"
        midi_path.write_bytes(midi)
        length = pretty_midi.PrettyMIDI(str(midi_path)).get_end_time() + RENDER_TAIL_SEC
        data.render_wav(midi_path, wav_path, length)


def real_environment() -> dict:
    from eval import prod

    runtime = prod.require_real_basic_pitch()  # arm A must really be Basic Pitch
    weights = prod.inf.JOINT_WEIGHTS_PATH
    if not weights.exists():
        raise RuntimeError(f"model weights missing at {weights}; set MODEL_WEIGHTS_URL or copy them in")

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=False).stdout.strip()

    import torch

    return {
        "basic_pitch": runtime,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "max_analysis_duration_sec": prod.inf.MAX_ANALYSIS_DURATION_SEC,
    }


def _print_score(s: dict) -> None:
    w = s["wins"]
    print(f"Basic Pitch preferred: {w['basic_pitch']}   fallback preferred: {w['fallback']}   "
          f"same: {s['same']}   unrated: {s['unrated']}")
    print(f"Sign test over {s['decided']} decided trials (ties left out): p = {s['p_value']:.3f}")
    c = s["identical"]
    if c["pairs"]:
        print(f"Control: {c['pairs']} pairs were byte-identical; rated same {c['rated_same']}, "
              f"rated different {c['rated_different']}.")
    print("p < 0.05 is weak evidence of a real preference; with few trials a real but small "
          "difference can easily give p > 0.05. Trials from the same clip are not independent.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.listening", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    make = sub.add_parser("make", help="generate a blind A/B session")
    make.add_argument("clips", nargs="+", type=Path, help="audio files (wav, mp3, ...)")
    make.add_argument("--out", type=Path, required=True, help="new folder for the session")
    make.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    make.add_argument("--temperatures", type=float, nargs="+", default=[0.8, 1.2])
    make.add_argument("--shuffle-seed", type=int, default=None,
                      help="fixes the A/B order; random (and recorded in the key) if omitted")
    sc = sub.add_parser("score", help="unblind a filled-in ratings.csv")
    sc.add_argument("out", type=Path)
    args = parser.parse_args(argv)

    if args.cmd == "score":
        _print_score(score_session(args.out))
        return 0

    stems = [p.stem for p in args.clips]
    if len(set(stems)) != len(stems):
        parser.error("clip file names must be unique")
    shuffle_seed = args.shuffle_seed if args.shuffle_seed is not None else random.SystemRandom().randrange(2**31)
    key = build_session(
        {p.stem: p.read_bytes() for p in args.clips},
        seeds=args.seeds,
        temperatures=args.temperatures,
        out_dir=args.out,
        shuffle_seed=shuffle_seed,
        transcribe=real_transcribe,
        generate=real_generate,
        render=real_render,
        environment=real_environment(),
    )
    print(f"{len(key['trials'])} trials written to {args.out / 'listen'}")
    print(f"Fill in {args.out / 'ratings.csv'} with A, B or same. Don't open {args.out / 'key'} until done.")
    same_notes = [c for c, info in key["clips"].items() if info["same_notes"]]
    if same_notes:
        print(f"Note: both detectors gave identical notes for {same_notes}; those trials can't differ by input.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
