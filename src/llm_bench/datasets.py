"""Prepare reproducible, token-counted workloads before measuring requests."""

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

from tokenizers import Tokenizer

SHAREGPT_URL = (
    "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/"
    "resolve/cbd955b7b768256343d0dcf7024733cc52683e56/"
    "ShareGPT_V2_unfiltered_cleaned_split.json"
)

_WORDS = (
    "apple banana bird book cat cloud dog earth garden green tree house river "
    "snow water mountain stone grass forest sky yellow red blue circle light "
    "ocean picture clock table bread moon sun boat summer winter rain flower"
).split()


class DatasetError(ValueError):
    """The workload cannot be built from the given settings and data."""


@dataclass(frozen=True)
class Dataset:
    prompts: tuple[str, ...] = field(repr=False)
    input_tokens: tuple[int, ...]
    output_caps: tuple[int, ...]
    fingerprint: str
    source_ids: tuple[int, ...] | None = None


def load_sharegpt(
    path: Path,
    tokenizer_path: Path,
    *,
    count: int = 500,
    seed: int = 0,
    input_min: int = 1,
    input_max: int = 1024,
    output_min: int = 1,
    output_max: int = 256,
) -> Dataset:
    """Sample first human/assistant pairs from a local ShareGPT JSON array."""
    _validate_lengths(count, input_min, input_max, output_min, output_max)
    tokenizer = _load_tokenizer(tokenizer_path)
    try:
        with path.open(encoding="utf-8") as source:
            records = json.load(source)
    except (OSError, ValueError, RecursionError):
        raise DatasetError("Cannot read ShareGPT source as UTF-8 JSON") from None
    if not isinstance(records, list):
        raise DatasetError("ShareGPT source must be a JSON array")

    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)
    prompts: list[str] = []
    inputs: list[int] = []
    outputs: list[int] = []
    source_ids: list[int] = []
    for index in indices:
        row = records[index]
        turns = row.get("conversations") if isinstance(row, dict) else None
        if not isinstance(turns, list) or len(turns) < 2:
            continue
        prompt, answer = _turn(turns[0], "human"), _turn(turns[1], "gpt")
        if prompt is None or answer is None:
            continue
        input_length = _length(tokenizer, prompt)
        if not input_min <= input_length <= input_max:
            continue
        output_length = _length(tokenizer, answer)
        if not output_min <= output_length <= output_max:
            continue
        prompts.append(prompt)
        inputs.append(input_length)
        outputs.append(output_length)
        source_ids.append(index)
        if len(prompts) == count:
            return _dataset(prompts, inputs, outputs, tuple(source_ids))
    raise DatasetError(f"ShareGPT has fewer than {count} matching conversations")


def generate_synthetic(
    tokenizer_path: Path,
    *,
    count: int = 500,
    seed: int = 0,
    input_min: int = 64,
    input_max: int = 256,
    output_min: int = 16,
    output_max: int = 64,
    prefix_tokens: int = 0,
    input_distribution: dict[int, float] | None = None,
    output_distribution: dict[int, float] | None = None,
) -> Dataset:
    """Sample independent lengths within inclusive bounds, uniformly or by weight."""
    _validate_lengths(count, input_min, input_max, output_min, output_max)
    if not 0 <= prefix_tokens <= input_min:
        raise DatasetError("prefix_tokens must be between zero and input_min")
    tokenizer = _load_tokenizer(tokenizer_path)
    fragments: dict[int, str] = {}
    for word in _WORDS:
        fragment = f" {word}"
        ids = tokenizer.encode(fragment, add_special_tokens=False).ids
        if len(ids) == 1:
            fragments[ids[0]] = fragment
    if len(fragments) < 2:
        raise DatasetError("Tokenizer does not support synthetic input construction")

    words = list(fragments.values())
    lengths_rng = random.Random(seed)
    words_rng = random.Random(f"synthetic:{seed}")
    prefix = "".join(words_rng.choices(words, k=prefix_tokens))
    input_weights = _distribution(input_distribution, input_min, input_max)
    output_weights = _distribution(output_distribution, output_min, output_max)
    prompts: list[str] = []
    inputs: list[int] = []
    outputs: list[int] = []
    for _ in range(count):
        input_length = (
            lengths_rng.randint(input_min, input_max)
            if input_weights is None
            else lengths_rng.choices(*input_weights)[0]
        )
        output_limit = (
            lengths_rng.randint(output_min, output_max)
            if output_weights is None
            else lengths_rng.choices(*output_weights)[0]
        )
        prompt = prefix + "".join(
            words_rng.choices(words, k=input_length - prefix_tokens)
        )
        if _length(tokenizer, prompt) != input_length:
            raise DatasetError(
                "Tokenizer cannot produce the requested synthetic input length"
            )
        prompts.append(prompt)
        inputs.append(input_length)
        outputs.append(output_limit)
    return _dataset(prompts, inputs, outputs)


def _distribution(
    weights: dict[int, float] | None, low: int, high: int
) -> tuple[list[int], list[float]] | None:
    if weights is None:
        return None
    message = (
        "Length distribution needs positive finite weights within the token bounds"
    )
    try:
        if (
            not weights
            or any(
                type(length) is not int
                or not low <= length <= high
                or type(weight) not in {int, float}
                or not math.isfinite(weight)
                or weight <= 0
                for length, weight in weights.items()
            )
            or not math.isfinite(sum(weights.values()))
        ):
            raise DatasetError(message)
    except OverflowError:
        raise DatasetError(message) from None
    lengths = sorted(weights)
    return lengths, [weights[length] for length in lengths]


def _dataset(
    prompts: list[str],
    inputs: list[int],
    outputs: list[int],
    source_ids: tuple[int, ...] | None = None,
) -> Dataset:
    payload = json.dumps(
        list(zip(prompts, inputs, outputs, strict=True)), ensure_ascii=False
    )
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return Dataset(
        tuple(prompts), tuple(inputs), tuple(outputs), fingerprint, source_ids
    )


def _validate_lengths(
    count: int, input_min: int, input_max: int, output_min: int, output_max: int
) -> None:
    if (
        count < 1
        or not 1 <= input_min <= input_max
        or not 1 <= output_min <= output_max
    ):
        raise DatasetError(
            "Dataset count and ordered token length bounds must be positive"
        )


def _load_tokenizer(path: Path) -> Tokenizer:
    try:
        tokenizer = Tokenizer.from_file(str(path))
    except Exception:
        raise DatasetError("Cannot read tokenizer.json") from None
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def _length(tokenizer: Tokenizer, value: str) -> int:
    return len(tokenizer.encode(value, add_special_tokens=False).ids)


def _turn(value: object, role: str) -> str | None:
    if not isinstance(value, dict) or value.get("from") != role:
        return None
    text = value.get("value")
    if not isinstance(text, str) or not text.strip() or "\0" in text:
        return None
    try:
        text.encode("utf-8")
    except UnicodeError:
        return None
    return text
