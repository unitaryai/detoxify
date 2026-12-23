import pandas as pd
import pytest
from src.data_loaders import JigsawDataBias, JigsawDataMultilingual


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
