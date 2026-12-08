# NovaGPT

Экспериментальная компактная русскоязычная языковая модель.
Проект использует архитектуру Llama, создаёт собственные веса и поддерживает экспорт в GGUF для llama.cpp.

## Требования

- Python 3.10+
- PyTorch 2.2+
- Не менее 1 ГБ свободной памяти

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Обучение на CPU

```bash
mkdir -p tokenizer
python tools/train_tokenizer.py
python train.py --epochs 3 --batch-size 4 --block-size 256
python generate.py --prompt "Привет" --max-new-tokens 64
```

## Экспорт в llama.cpp/GGUF

```bash
git clone https://github.com/ggml-org/llama.cpp.git
python llama.cpp/convert_hf_to_gguf.py checkpoints/nova-mini --outfile nova-mini.gguf
llama-cli -m nova-mini.gguf -p "Привет" -n 64
```

Для сборки llama.cpp следуйте инструкциям репозитория llama.cpp. Модель обучается с нуля; качество зависит от размера корпуса и числа эпох.
