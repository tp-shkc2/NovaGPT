import argparse
from pathlib import Path

import sentencepiece as spm


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение русского/английского BPE-токенизатора")
    parser.add_argument("--corpus", default="data/train.txt")
    parser.add_argument("--output-dir", default="tokenizer")
    parser.add_argument("--vocab-size", type=int, default=1024)
    args = parser.parse_args()

    corpus = Path(args.corpus)
    if not corpus.exists():
        raise FileNotFoundError(f"Не найден корпус: {corpus}")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(output / "tokenizer"),
        vocab_size=args.vocab_size,
        model_type="bpe",
        character_coverage=0.9995,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=-1,
        hard_vocab_limit=False,
        shuffle_input_sentence=False,
    )
    print(f"Токенизатор сохранён: {output / 'tokenizer.model'}")


if __name__ == "__main__":
    main()
