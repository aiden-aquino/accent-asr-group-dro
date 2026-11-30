"""Shared EdAcc loading for training, evaluation and clustering.

Everything goes through metadata/split.json, so every script uses the same
speakers. Audio is decoded here (soundfile) and resampled from EdAcc's
32 kHz to Whisper's 16 kHz.

Two loading modes:
  streaming=True   reads rows from Hugging Face on the fly and keeps only the
                   first `max_utts` matching ones in memory (laptop / CPU
                   smoke tests; nothing is saved to disk)
  streaming=False  downloads the full dataset once (~7 GB, GPU machine);
                   rows are memory-mapped and decoded lazily
"""

import io
import json
import re
from pathlib import Path

import numpy as np

DATASET = "edinburghcstr/edacc"
HF_SPLITS = ["validation", "test"]
TARGET_SR = 16000
MAX_SECONDS = 30.0  # Whisper's input window; longer clips can't be trained on
IGNORE_MARK = "IGNORE_TIME_SEGMENT_IN_SCORING"
TAG_RE = re.compile(r"<[^>]*>")  # <LAUGH>, <DTMF>, <OVERLAP>, <NO-SPEECH>, ...

ROOT = Path(__file__).resolve().parent.parent
SPLIT_PATH = ROOT / "metadata" / "split.json"


def clean_text(text):
    """Reference text with EdAcc event tags removed, lower-cased.
    Returns '' for segments that should be skipped."""
    if IGNORE_MARK in text:
        return ""
    return " ".join(TAG_RE.sub(" ", text).split()).lower()


def load_split(path=SPLIT_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_groups(kind, split=None, path=None):
    """Speaker -> group label.
    kind='true' uses the true-label groups in split.json; 'cluster' and
    'random' read a {speaker: group} JSON written by cluster.py."""
    if kind == "true":
        return dict((split or load_split())["group"])
    if path is None:
        path = ROOT / "metadata" / f"groups_{kind}.json"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {s: str(g) for s, g in data["group"].items()}


def decode_audio(audio_bytes):
    """WAV bytes -> mono float32 at 16 kHz."""
    import soundfile as sf
    import torch
    import torchaudio.functional as AF

    a, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != TARGET_SR:
        a = AF.resample(torch.from_numpy(a), sr, TARGET_SR).numpy()
    return a


class EdAccUtterances:
    """A list-like collection of usable utterances for a set of speakers.

    Item i is a dict: speaker, text (cleaned), audio (float32, 16 kHz).
    Utterances are skipped if their cleaned text is empty (IGNORE segments,
    tag-only segments) or if they are longer than MAX_SECONDS.
    max_rows (streaming only) stops after that many raw rows per HF split.
    """

    def __init__(self, speakers, streaming=False, max_utts=None,
                 max_utts_per_speaker=None, seed=0, max_rows=None):
        from datasets import Audio, concatenate_datasets, load_dataset

        speakers = set(speakers)
        self.streaming = streaming
        if streaming:
            self.rows = []
            per_spk = {}
            for split in HF_SPLITS:
                ds = load_dataset(DATASET, split=split, streaming=True)
                ds = ds.cast_column("audio", Audio(decode=False))
                for row, ex in enumerate(ds):
                    if max_rows and row >= max_rows:
                        break  # smoke tests: bound how much gets streamed
                    s = ex["speaker"]
                    if s not in speakers or not clean_text(ex["text"]):
                        continue
                    if max_utts_per_speaker and per_spk.get(s, 0) >= max_utts_per_speaker:
                        continue
                    audio = decode_audio(ex["audio"]["bytes"])
                    if len(audio) > MAX_SECONDS * TARGET_SR:
                        continue
                    per_spk[s] = per_spk.get(s, 0) + 1
                    self.rows.append({"speaker": s,
                                      "text": clean_text(ex["text"]),
                                      "audio": audio})
                    if max_utts and len(self.rows) >= max_utts:
                        return
        else:
            parts = [load_dataset(DATASET, split=s) for s in HF_SPLITS]
            ds = concatenate_datasets(parts).cast_column("audio", Audio(decode=False))
            ds = ds.filter(lambda s, t: s in speakers and bool(clean_text(t)),
                           input_columns=["speaker", "text"])
            ds = ds.filter(_short_enough, input_columns=["audio"])
            if max_utts_per_speaker:
                rng = np.random.default_rng(seed)
                spk = np.array(ds["speaker"])
                keep = []
                for s in sorted(set(spk)):
                    idx = np.flatnonzero(spk == s)
                    if len(idx) > max_utts_per_speaker:
                        idx = np.sort(rng.choice(idx, max_utts_per_speaker,
                                                 replace=False))
                    keep.extend(idx.tolist())
                ds = ds.select(sorted(keep))
            if max_utts:
                ds = ds.select(range(min(max_utts, len(ds))))
            self.ds = ds
            self._speakers = list(ds["speaker"])
            self._texts = [clean_text(t) for t in ds["text"]]

    def __len__(self):
        return len(self.rows) if self.streaming else len(self.ds)

    def __getitem__(self, i):
        if self.streaming:
            return self.rows[i]
        ex = self.ds[int(i)]
        return {"speaker": ex["speaker"], "text": clean_text(ex["text"]),
                "audio": decode_audio(ex["audio"]["bytes"])}

    def speakers(self):
        """Speaker of every item, without decoding audio."""
        if self.streaming:
            return [r["speaker"] for r in self.rows]
        return self._speakers

    def texts(self):
        """Cleaned reference text of every item, without decoding audio."""
        if self.streaming:
            return [r["text"] for r in self.rows]
        return self._texts


def _short_enough(audio):
    import soundfile as sf
    info = sf.info(io.BytesIO(audio["bytes"]))
    return info.duration <= MAX_SECONDS


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"
