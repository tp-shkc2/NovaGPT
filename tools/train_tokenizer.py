import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="data/corpus.txt",
    model_prefix="tokenizer/nova",
    vocab_size=2000,
    model_type="bpe",
    character_coverage=0.9995,
    bos_id=1,
    eos_id=2,
    unk_id=0,
    pad_id=0,
    bos_piece="<s>",
    eos_piece="</s>",
    unk_piece="<unk>",
)
