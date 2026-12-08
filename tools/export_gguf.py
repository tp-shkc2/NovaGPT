import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Конвертация checkpoint в GGUF для llama.cpp")
    parser.add_argument("--checkpoint", default="checkpoints/nova-mini")
    parser.add_argument("--llama-cpp", default="llama.cpp")
    parser.add_argument("--output", default="nova-mini-f16.gguf")
    parser.add_argument("--outtype", choices=["f16", "f32"], default="f16")
    args = parser.parse_args()

    converter = Path(args.llama_cpp) / "convert_hf_to_gguf.py"
    if not converter.is_file():
        sys.exit(f"Не найден {converter}. Клонируйте ggml-org/llama.cpp и повторите.")
    checkpoint = Path(args.checkpoint)
    if not (checkpoint / "config.json").exists():
        sys.exit(f"Не найден checkpoint: {checkpoint}. Сначала обучите модель.")
    subprocess.run([
        sys.executable, str(converter), str(checkpoint),
        "--outfile", args.output, "--outtype", args.outtype,
    ], check=True)
    print(f"Готово: {Path(args.output).resolve()}")
    print("Для меньшего файла используйте llama-quantize из сборки llama.cpp.")


if __name__ == "__main__":
    main()
