import json
from pathlib import Path
import tempfile
import unittest

from methods.scoring_fusion.adapter import CONFIG, WEIGHTS, PIN, PUBLIC, checksum
from methods.scoring_fusion.transport import adapter_bytes


class PortableAdapter(unittest.TestCase):
    def test_strict_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            config=folder/CONFIG
            config.write_text(json.dumps(PUBLIC))
            self.assertEqual(checksum(folder/WEIGHTS,verified=True),PIN)
            for changed in (dict(rank=16),dict(adapter_sha="0"*64),dict(secrets="extra")):
                config.write_text(json.dumps({**PUBLIC,**changed}))
                with self.assertRaises(ValueError):
                    checksum(folder/WEIGHTS)
            config.write_text(json.dumps(PUBLIC))
            (folder/WEIGHTS).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                adapter_bytes(folder/WEIGHTS)

    def test_training_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/"training.json").write_text(json.dumps(dict(adapter_sha="one")))
            self.assertEqual(checksum(folder/WEIGHTS),"one")
            (folder/"verified.json").write_text(json.dumps(dict(adapter_sha="two")))
            with self.assertRaises(ValueError):
                checksum(folder/WEIGHTS,verified=True)
