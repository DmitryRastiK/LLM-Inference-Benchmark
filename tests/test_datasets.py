import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from llm_bench.datasets import DatasetError, generate_synthetic, load_sharegpt


@pytest.fixture
def tokenizer_path(tmp_path: Path) -> Path:
    words = "[UNK] apple banana bird book cat cloud dog earth garden green tree".split()
    tokenizer = Tokenizer(
        models.WordLevel(dict(zip(words, range(len(words)))), "[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return path


def test_synthetic_lengths_and_shared_prefix(tokenizer_path: Path) -> None:
    settings = {
        "count": 30,
        "seed": 42,
        "input_min": 4,
        "input_max": 8,
        "output_min": 2,
        "output_max": 5,
        "prefix_tokens": 2,
    }
    dataset = generate_synthetic(tokenizer_path, **settings)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    assert len(dataset.prompts) == 30
    assert dataset.input_tokens == tuple(
        len(tokenizer.encode(prompt).ids) for prompt in dataset.prompts
    )
    assert set(dataset.input_tokens) == set(range(4, 9))
    assert set(dataset.output_caps) == set(range(2, 6))
    assert len({tuple(prompt.split()[:2]) for prompt in dataset.prompts}) == 1
    assert len(set(dataset.prompts)) > 1
    assert dataset == generate_synthetic(tokenizer_path, **settings)
    assert dataset.prompts[0] not in repr(dataset)
    settings["seed"] = 43
    assert (
        dataset.fingerprint
        != generate_synthetic(tokenizer_path, **settings).fingerprint
    )


def test_sharegpt_uses_500_valid_seeded_rows(
    tmp_path: Path, tokenizer_path: Path
) -> None:
    source = tmp_path / "ShareGPT_V2_unfiltered_cleaned_split.json"
    rows = [
        {
            "conversations": [
                {"from": "human", "value": f"book\n{index}"},
                {"from": "gpt", "value": "cloud tree"},
            ]
        }
        for index in range(510)
    ]
    source.write_text(json.dumps(rows + [{}, {"conversations": [1, 2]}]))
    dataset = load_sharegpt(source, tokenizer_path, seed=7, input_max=2, output_max=2)
    assert dataset.source_ids is not None
    assert len(set(dataset.source_ids)) == len(dataset.prompts) == 500
    assert dataset.prompts == tuple(f"book\n{index}" for index in dataset.source_ids)
    assert dataset.input_tokens == dataset.output_caps == (2,) * 500
    assert dataset == load_sharegpt(
        source, tokenizer_path, seed=7, input_max=2, output_max=2
    )
    with pytest.raises(DatasetError, match="matching conversations"):
        load_sharegpt(source, tokenizer_path, count=1, output_max=1)


def test_bad_file_and_bounds_do_not_echo_source(
    tmp_path: Path, tokenizer_path: Path
) -> None:
    source = tmp_path / "private-dataset.json"
    source.write_text('{"confidential": "unterminated')
    with pytest.raises(DatasetError, match="read ShareGPT") as captured:
        load_sharegpt(source, tokenizer_path)
    assert "confidential" not in str(captured.value)
    assert source.name not in str(captured.value)
    with pytest.raises(DatasetError, match="prefix_tokens"):
        generate_synthetic(tokenizer_path, input_min=2, prefix_tokens=3)


def test_synthetic_weighted_lengths_and_global_limit(tokenizer_path: Path) -> None:
    from llm_bench.config import load_config

    config = tokenizer_path.with_name("profile.yaml")
    config.write_text(
        """
target:
  base_url: http://localhost/v1
  model: test
workload:
  dataset: synthetic
  tokenizer_file: tokenizer.json
  count: 50
  input_min: 4
  input_max: 8
  output_min: 4
  output_max: 8
  input_distribution: {4: 1, 8: 3}
  output_distribution: {6: 1}
generation:
  max_tokens: 5
""",
        encoding="utf-8",
    )
    result = load_config(config, {}).workload
    assert set(result.input_tokens_by_prompt or ()) == {4, 8}
    assert result.max_tokens_by_prompt == (5,) * 50
    assert result == load_config(config, {}).workload

    with pytest.raises(DatasetError, match="distribution"):
        generate_synthetic(tokenizer_path, input_distribution={64: float("inf")})
