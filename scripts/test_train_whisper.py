"""Fixture-only tests for the standalone training runner's input and step logic."""

import itertools
import json
from pathlib import Path
import tempfile
import unittest

from scripts.train_whisper import Example, label_ids, projected_step_limit, read_manifest, shuffled_batches


class TrainWhisperTests(unittest.TestCase):
    def test_manifest_uses_prepared_text_and_resolves_audio(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / "audio.wav"
            audio.touch()
            manifest = root / "train.jsonl"
            manifest.write_text(json.dumps({"audio_filepath": "audio.wav", "text": "can lah",
                                            "source_text": "<Speaker1>: can lah"}) + "\n", encoding="utf-8")
            self.assertEqual(read_manifest(manifest, root), [Example(audio.resolve(), "can lah")])

    def test_manifest_rejects_audio_outside_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            root = parent / "root"
            root.mkdir()
            (parent / "outside.wav").touch()
            manifest = root / "train.jsonl"
            manifest.write_text(json.dumps({"audio_filepath": "../outside.wav", "text": "can lah"}) + "\n",
                                encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid audio file"):
                read_manifest(manifest, root)

    def test_manifest_rejects_missing_or_blank_training_text(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "audio.wav").touch()
            manifest = root / "train.jsonl"
            manifest.write_text(json.dumps({"audio_filepath": "audio.wav", "text": " ",
                                            "source_text": "can lah"}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Empty training text"):
                read_manifest(manifest, root)

    def test_each_shuffled_epoch_contains_all_examples_and_is_repeatable(self):
        examples = [Example(Path(f"{i}.wav"), str(i)) for i in range(7)]
        first = list(itertools.islice(shuffled_batches(examples, 3, 123), 6))
        again = list(itertools.islice(shuffled_batches(examples, 3, 123), 6))
        self.assertEqual(first, again)
        for epoch in (first[:3], first[3:]):
            self.assertEqual([len(batch) for batch in epoch], [3, 3, 1])
            self.assertCountEqual(list(itertools.chain.from_iterable(epoch)), examples)

    def test_decoder_labels_keep_language_task_eos_and_mask_padding(self):
        start, language, transcribe, notimestamps, eos = 1, 2, 3, 4, 5
        targets = [[start, language, transcribe, notimestamps, 6, eos],
                   [start, language, transcribe, notimestamps, 7, 8, eos]]
        self.assertEqual(label_ids(targets, start, 6),
                         [[language, transcribe, notimestamps, 6, eos, -100],
                          [language, transcribe, notimestamps, 7, 8, eos]])
        with self.assertRaisesRegex(ValueError, "decoder limits"):
            label_ids(targets, start, 5)
        with self.assertRaisesRegex(ValueError, "decoder start token"):
            label_ids([[2, 6, eos]], start, 6)

    def test_pilot_projection_respects_time_and_maximum_steps(self):
        self.assertEqual(projected_step_limit(50, 100, 300, 244), 150)
        self.assertEqual(projected_step_limit(50, 25, 300, 244), 244)
        self.assertEqual(projected_step_limit(50, 100, 99, 244), 50)


if __name__ == "__main__":
    unittest.main()
