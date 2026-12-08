import argparse
import json
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerFast

from novagpt.model import build_model, parameter_count
from novagpt.utils import next_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--tokenizer", default="tokenizer")
    parser.add_argument("--output", default="checkpoints/nova-mini")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args()

    text = Path(args.corpus).read_text(encoding="utf-8")
    chunks = [line.strip() for line in text.splitlines() if line.strip()]
    if len(chunks) < 2:
        raise ValueError("Нужны минимум две непустые строки в корпусе")

    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = build_model(len(tokenizer))
    print(f"Параметров: {parameter_count(model):,}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        batches = 0
        for i in range(0, len(chunks), args.batch_size):
            batch = chunks[i:i + args.batch_size]
            input_ids, attention_mask, labels = next_batch(
                batch, tokenizer, args.block_size
            )
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item()
            batches += 1

        average = total_loss / max(batches, 1)
        print(f"Эпоха {epoch + 1}/{args.epochs}: loss={average:.4f}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    print(f"Модель сохранена в {output}")


if __name__ == "__main__":
    main()
