"""Training on the user's own clips: dataset rules, the run, and the head switch.

Features are synthetic here (the real extractor needs a video); everything
else — split, training, saving, switching heads — is the real code.
"""
import importlib
import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np


class TrainingFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        os.environ["TRAINING_DIR"] = str(Path(cls.tmp.name) / "data")
        os.environ["SHOT_MODEL_CUSTOM"] = str(Path(cls.tmp.name) / "custom.pth")
        import shot_model
        import training
        cls.shot_model = importlib.reload(shot_model)
        cls.training = importlib.reload(training)
        if not cls.shot_model.available():
            raise unittest.SkipTest("shot model weights not present")
        rng = np.random.default_rng(0)
        protos = {"cover": rng.normal(0, 1, 1280), "pull": rng.normal(0, 1, 1280)}

        def fake_features(path, start=0.0, end=None):
            label = Path(path).stem.split("-")[0]
            x = protos[label][None, :] + rng.normal(0, 0.3, (40, 1280))
            return x.astype(np.float16), 40

        cls.shot_model.extract_features = fake_features
        cls.dir = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("TRAINING_DIR", None)
        os.environ.pop("SHOT_MODEL_CUSTOM", None)
        cls.tmp.cleanup()
        import shot_model
        import training
        importlib.reload(shot_model)
        importlib.reload(training)

    def test_flow(self):
        t = self.training
        self.assertFalse(t.add_sample(str(self.dir / "cover-x.mp4"), "Moonwalk")["ok"])
        st = t.status()
        self.assertFalse(st["ready"])
        self.assertFalse(t.start_training()["ok"])          # refuses with too little data

        for i in range(5):
            self.assertTrue(t.add_sample(str(self.dir / f"cover-{i}.mp4"), "Cover drive")["ok"])
            self.assertTrue(t.add_sample(str(self.dir / f"pull-{i}.mp4"), "pull")["ok"])
        st = t.status()
        self.assertTrue(st["ready"], st)
        self.assertEqual({c["key"]: c["n"] for c in st["counts"]}["cover"], 5)

        sid = t.list_samples()[0]["id"]
        self.assertTrue(t.delete_sample(sid)["ok"])
        self.assertEqual(len(t.list_samples()), 9)

        self.assertTrue(t.start_training(epochs=8, lr=1e-3)["ok"])
        for _ in range(600):
            if t.job()["state"] != "running":
                break
            time.sleep(0.1)
        job = t.job()
        self.assertEqual(job["state"], "done", job)
        meta = job["result"]
        self.assertGreater(meta["valClips"], 0)
        self.assertIsNotNone(meta["baseValAcc"])
        self.assertGreaterEqual(meta["customValAcc"], 50.0)
        self.assertTrue(self.shot_model.CUSTOM_PATH.exists())

        # The shipped checkpoint is untouched; switching heads is reversible.
        self.assertEqual(self.shot_model.set_head("custom"), "custom")
        self.assertEqual(self.shot_model.info()["head"], "custom")
        self.assertEqual(self.shot_model.set_head("base"), "base")


if __name__ == "__main__":
    unittest.main()
