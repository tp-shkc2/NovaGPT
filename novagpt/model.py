from transformers import LlamaConfig, LlamaForCausalLM


def build_model(vocab_size: int, bos_token_id: int = 1, eos_token_id: int = 2,
                pad_token_id: int = 2) -> LlamaForCausalLM:
    """Создаёт компактную Llama-модель с нуля, совместимую с конвертером GGUF."""
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=192,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=6,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rms_norm_eps=1e-5,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(config)
    model.config.architectures = ["LlamaForCausalLM"]
    return model


def parameter_count(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
