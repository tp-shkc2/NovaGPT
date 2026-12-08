from pathlib import Path
from typing import Iterable

import torch
from transformers import PreTrainedTokenizerFast


def load_tokenizer(path: str) -> PreTrainedTokenizerFast:
    tokenizer = PreTrainedTokenizerFast.from_pretrained(path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def next_batch(
    texts: Iterable[str],
    tokenizer: PreTrainedTokenizerFast,
    block_size: int,
):
    encoded = tokenizer(
        list(texts),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=block_size,
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    return input_ids, attention_mask, labels


def save_text(path: str, text: str) -> None:
    Path(path).write_text(text, encoding="utf-8")
