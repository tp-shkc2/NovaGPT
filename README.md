# NovaGPT

NovaGPT — небольшой экспериментальный русско-английский текстовый ИИ. Проект создаёт веса с нуля и использует архитектуру Llama, которую умеет конвертировать llama.cpp.

> В репозитории находятся исходный код и маленький демонстрационный корпус, но **не готовый GGUF-файл**. Обученную модель и файл `.gguf` нужно создать локально командами ниже. Модель около 2 млн параметров обучается на малом корпусе только для демонстрации: она не будет сопоставима с современными чат-ботами и может отвечать бессвязно или ошибаться в математике. Примеры в корпусе лишь задают желаемую манеру и идентичность, но не гарантируют поведение.

## Запуск в приложении с поддержкой GGUF

После экспорта файл `nova-mini-f16.gguf` можно открыть в любой совместимой программе, например **LM Studio**, **KoboldCpp**, **Jan** или в приложениях на базе llama.cpp. Для этого не требуется запускать модель в Termux. Совместимость конкретного приложения зависит от версии его llama.cpp.

## Создание модели (Windows, macOS, Linux)

Нужен Python 3.10–3.12. Для экономии ресурсов по умолчанию используется CPU и не более двух CPU-потоков. Установка PyTorch может занять место на диске.

```bash
git clone https://github.com/tp-shkc2/NovaGPT.git
cd NovaGPT
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Собери токенизатор и обучи модель:

```bash
python tools/train_tokenizer.py
python train.py --epochs 20 --threads 2
```

В Windows вместо `python` при необходимости используй `py`. Обучение будет зависеть от компьютера; даже на маленьк��й модели оно может занять заметное время. Для теста можно использовать `--epochs 1`. Учебный набор примеров очень мал — для полезного качества нужен значительно более крупный, лицензированный корпус.

Проверка генерации:

```bash
python generate.py --prompt "Кто ты?"
python generate.py --prompt "What is 6 * 7?"
```

## Экспорт в GGUF и запуск

Скачай llama.cpp и установи его Python-зависимости согласно его README. Конвертация требует обученного checkpoint:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
python -m pip install -r llama.cpp/requirements.txt
python tools/export_gguf.py --llama-cpp llama.cpp --output nova-mini-f16.gguf
```

Далее открой `nova-mini-f16.gguf` в LM Studio/Jan/KoboldCpp либо запусти собранный `llama-cli`:

```bash
llama-cli -m nova-mini-f16.gguf -p "Пользователь: Кто ты?\nNova:" -n 80
```

Файл F16 можно дополнительно квантовать утилитой `llama-quantize` из сборки llama.cpp. Веса и токенизатор создаются для эксперимента; не загружай их как будто это проверенная или качественная модель.
