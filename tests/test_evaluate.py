import json

import model_eval.evaluate as evaluate
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader


class FixedClassifier(torch.nn.Module):
    def __init__(self, config):
        super().__init__()

    def forward(self, x):
        return torch.zeros(len(x), 1)


@pytest.mark.parametrize("ids", [["00001cee341fdb12", "0000247867823ef7"], [1, 2]])
def test_test_classifier_returns_ids(tmp_path, monkeypatch, ids):
    test_csv = tmp_path / "test.csv"
    pd.DataFrame({"id": ids, "comment_text": ["a", "b"], "toxic": [0, 1]}).to_csv(test_csv, index=False)
    checkpoint = tmp_path / "model.ckpt"
    torch.save({"state_dict": {}}, checkpoint)
    monkeypatch.setattr(evaluate, "ToxicClassifier", FixedClassifier)
    monkeypatch.setattr(evaluate, "DataLoader", lambda dataset, **kwargs: DataLoader(dataset, kwargs["batch_size"]))
    config = {
        "batch_size": 2,
        "dataset": {"type": "JigsawDataOriginal", "args": {"classes": ["toxicity"], "add_test_labels": False}},
    }

    results = evaluate.test_classifier(config, str(test_csv), checkpoint, device="cpu")

    assert results["ids"] == ids
    json.dumps(results)
