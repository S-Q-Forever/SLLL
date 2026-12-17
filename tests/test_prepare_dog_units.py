import json
import wave

import pytest

from research.prepare_dog_units import prepare, validate_units


def record():
    return {"tokens": [0, 249], "run_lengths": [2, 1], "raw_tokens": [0, 0, 249]}


@pytest.mark.parametrize("key,value", [
    ("tokens", [True, 249]), ("tokens", [0, 250]),
    ("run_lengths", [1, 2]), ("run_lengths", [2, 0]),
    ("raw_tokens", [0, 249, 249]), ("raw_tokens", []),
])
def test_corrupt_or_ambiguous_rle_is_rejected(key, value):
    row = record()
    row[key] = value
    with pytest.raises(ValueError):
        validate_units(row)


def test_rle_and_frames_are_both_retained():
    assert validate_units(record()) == ([0, 249], [2, 1], [0, 0, 249])


def inputs(tmp_path, duplicate_audio=False):
    paths = []
    for index, split in enumerate(("train", "valid")):
        wav_path = tmp_path / f"{split}.wav"
        with wave.open(str(wav_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(bytes([0 if duplicate_audio else index, 0]) * 1040)
        path = tmp_path / f"{split}.jsonl"
        row = {**record(), "sample_id": "audio_00000", "split": split,
               "audio_path": str(wav_path), "activity": "test semantic label",
               "environment": "indoors"}
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        paths.append(path)
    return paths


def test_export_separates_labels_and_qualifies_same_sample_id(tmp_path):
    train, valid = inputs(tmp_path)
    out = tmp_path / "prepared"
    manifest = prepare(train, valid, out)
    assert json.loads((out / "train.jsonl").read_text()) == {"input_ids": [2, 4, 253, 3]}
    provenance = json.loads((out / "train.provenance.jsonl").read_text())
    assert provenance["sequence_id"] == "train:audio_00000"
    assert provenance["frame_start_indices"] == [0, 2]
    assert provenance["run_lengths"] == [2, 1]
    assert "activity" not in provenance
    assert not manifest["strict_generalization_evaluation_ready"]
    assert not manifest["tokenization_reexecuted"]
    with pytest.raises(FileExistsError):
        prepare(train, valid, out)


def test_audio_leakage_is_rejected_before_output(tmp_path):
    train, valid = inputs(tmp_path, duplicate_audio=True)
    out = tmp_path / "prepared"
    with pytest.raises(ValueError, match="audio overlap"):
        prepare(train, valid, out)
    assert not out.exists()


def test_self_consistent_units_with_wrong_audio_length_are_rejected(tmp_path):
    train, valid = inputs(tmp_path)
    row = json.loads(train.read_text())
    row.update(tokens=[0], run_lengths=[4], raw_tokens=[0, 0, 0, 0])
    train.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="frame count"):
        prepare(train, valid, tmp_path / "prepared")
