import argparse
import random
from pathlib import Path

import torch
from transformers import LlamaTokenizer

from novagpt.model import build_model, parameter_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение NovaGPT на CPU или CUDA")
    parser.add_argument("--corpus", default="data/train.txt")
    parser.add_argument("--tokenizer", default="tokenizer")
    parser.add_argument("--output", default="checkpoints/nova-mini")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Не найден корпус: {corpus_path}")
    tokenizer_path = Path(args.tokenizer) / "tokenizer.model"
    if not tokenizer_path.exists():
        raise FileNotFoundError("Сначала выполните: python tools/train_tokenizer.py")

    torch.set_num_threads(max(1, args.threads))
    random.seed(42)
    torch.manual_seed(42)
    tokenizer = LlamaTokenizer(vocab_file=str(tokenizer_path),
                               unk_token="<unk>", bos_token="<s>",
                               eos_token="</s>", pad_token="</s>")

    text = corpus_path.read_text(encoding="utf-8")
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    token_ids.append(tokenizer.eos_token_id)
    if len(token_ids) < 4:
        raise ValueError("В корпусе слишком мало текста для обучения")

    block_size = min(args.block_size, 512)
    sequences = [token_ids[i:i + block_size + 1]
                 for i in range(0, len(token_ids) - 1, block_size)]
    sequences = [sequence for sequence in sequences if len(sequence) >= 2]
    if not sequences:
        raise ValueError("Не удалось подготовить обучающие последовательности")

    model = build_model(len(tokenizer), tokenizer.bos_token_id,
                        tokenizer.eos_token_id, tokenizer.pad_token_id)
    print(f"Параметров: {parameter_count(model):,}; последовательностей: {len(sequences)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    for epoch in range(args.epochs):
        random.shuffle(sequences)
        model.train()
        total_loss = 0.0
        steps = 0
        for start in range(0, len(sequences), args.batch_size):
            group = sequences[start:start + args.batch_size]
            width = max(len(sequence) for sequence in group)
            ids = torch.full((len(group), width), tokenizer.pad_token_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for row, sequence in enumerate(group):
                ids[row, :len(sequence)] = torch.tensor(sequence, dtype=torch.long)
                mask[row, :len(sequence)] = 1
            ids, mask = ids.to(device), mask.to(device)
            labels = ids.clone()
            labels[mask == 0] = -100

            outputs = model(input_ids=ids, attention_mask=mask, labels=labels)
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total_loss += outputs.loss.item()
            steps += 1
        print(f"Эпоха {epoch + 1}/{args.epochs}: loss={total_loss / max(steps, 1):.4f}")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    print(f"Checkpoint сохранён: {output.resolve()}")
    print("Это демонстрационный запуск; малый корпус не обеспечивает уровень готового чат-бота.")


if __name__ == "__main__":
    main()
