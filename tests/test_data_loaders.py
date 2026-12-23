import pandas as pd
import pytest
from src.data_loaders import JigsawDataBias, JigsawDataMultilingual, JigsawDataOriginal


@pytest.mark.parametrize("dataset_class", [JigsawDataBias, JigsawDataMultilingual])
def test_text_falls_back_to_comment_text_in_combined_files(tmp_path, dataset_class):
    translated = tmp_path / "translated.csv"
    pd.DataFrame({"id": [1], "comment_text": ["que bien"], "translated": ["nice day"], "toxic": [0]}).to_csv(
        translated, index=False
    )
    untranslated = tmp_path / "untranslated.csv"
    pd.DataFrame({"id": [2], "comment_text": ["you liar"], "toxic": [1]}).to_csv(untranslated, index=False)

    dataset = dataset_class(test_csv_file=[str(translated), str(untranslated)], train=False, classes=["toxicity"])

    assert [dataset[i][0] for i in range(len(dataset))] == ["nice day", "you liar"]


def test_original_labels_follow_class_order(tmp_path):
    csv_file = tmp_path / "train.csv"
    pd.DataFrame({"id": ["a"], "comment_text": ["nice day"], "toxic": [1], "insult": [0]}).to_csv(csv_file, index=False)

    dataset = JigsawDataOriginal(train_csv_file=str(csv_file), classes=["insult", "toxicity"])

    assert dataset[0][1]["multi_target"].tolist() == [0, 1]


def test_original_test_labels_use_renamed_classes(tmp_path):
    test_csv = tmp_path / "test.csv"
    pd.DataFrame({"id": ["a"], "comment_text": ["nice day"]}).to_csv(test_csv, index=False)
    columns = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    pd.DataFrame({"id": ["a"], **{column: [1] for column in columns}}).to_csv(tmp_path / "test_labels.csv", index=False)
    classes = ["toxicity", "severe_toxicity", "obscene", "threat", "insult", "identity_attack"]

    dataset = JigsawDataOriginal(test_csv_file=str(test_csv), train=False, classes=classes)

    assert dataset[0][1]["multi_target"].tolist() == [1] * 6
