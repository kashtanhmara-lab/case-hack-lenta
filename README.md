# Lenta Shelf Control

Улучшенный MVP для Lenta Tech Life Hack: локальное распознавание ценников на видео с робота.

## Что умеет

- Загружает видео через Streamlit UI.
- Извлекает кадры с заданным FPS.
- Улучшает качество кадра: CLAHE, denoise, sharpening.
- Ищет кандидаты ценников по трем сигналам:
  - плотные текстовые области;
  - светлые прямоугольные области;
  - насыщенные цветные промо-ценники.
- Запускает локальный OCR через PaddleOCR.
- Декодирует QR через pyzbar или OpenCV fallback.
- Парсит поля ценника и QR.
- Дедуплицирует ценники между кадрами.
- Экспортирует CSV со всеми колонками задания.
- Показывает диагностику: метрики, график детекций по кадрам, debug-превью с bbox.


## Исправление ошибки `No module named 'setuptools'`

На Windows выполните внутри активированного `.venv`:

```bash
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
streamlit run app.py
```

В версии v3 `setuptools` и `wheel` уже добавлены в `requirements.txt`.


## Запуск

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Если pyzbar не запускается

`pyzbar` требует системную библиотеку `zbar`.

Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y libzbar0
```

Если ставить zbar нельзя, можно удалить `pyzbar` из `requirements.txt`. QR fallback через OpenCV останется.

## Пресеты

- `fast`: быстрый прогон для проверки работоспособности.
- `balanced`: основной режим.
- `quality`: больше кадров и кандидатов, лучше для финального CSV.
- `debug`: высокая чувствительность для подбора параметров.

## Формат CSV

CSV содержит поля:

```text
filename, product_name, price_default, price_card, price_discount, barcode,
discount_amount, id_sku, print_datetime, code, additional_info, color,
special_symbols, frame_timestamp, x_min, y_min, x_max, y_max,
qr_code_barcode, price1_qr, price2_qr, price3_qr, price4_qr,
wholesale_level_1_count, wholesale_level_1_price,
wholesale_level_2_count, wholesale_level_2_price,
action_price_qr, action_code_qr
```

## Что улучшено во второй версии

- Новый UI в стиле Lenta Tech.
- Табы, карточки метрик, график детекций.
- Пресеты обработки.
- Регулируемая чувствительность.
- Более сильная детекция: текст + светлые прямоугольники + цветные промо-ценники.
- Оценка качества crop.
- Более аккуратная дедупликация.
- Улучшенный парсинг цен, SKU, даты, QR.
- Debug bbox с подписями.

## Рекомендованная стратегия для финального хакатона

1. Сначала прогнать видео в `fast`, чтобы проверить, что всё запускается.
2. Затем открыть `debug`, увеличить чувствительность и посмотреть bbox.
3. Для финального CSV использовать `quality`.
4. Если много ложных bbox — поднять `Минимальная площадь bbox`.
5. Если пропускает мелкие ценники — снизить `Минимальная площадь bbox` и поднять `Чувствительность`.

## Что улучшено в v4

По результату прогона `49_5_recognized.csv` было видно, что прежний пайплайн создавал много слабых строк:
названия были OCR-мусором, а цены/QR/SKU не заполнялись. В v4 добавлены:

- полноэкранный OCR кадра через PaddleOCR;
- группировка OCR-блоков вокруг цен, SKU, штрихкодов и других числовых якорей;
- строгий режим CSV, который отбрасывает строки без цены, SKU, QR, штрихкода или другого сильного признака;
- фильтр мусорных product_name;
- более терпимое извлечение цен, включая случаи вида `129 99`, `129 руб 99`, `12999`;
- улучшенная OCR-предобработка crop: несколько вариантов изображения вместо одного;
- UI-переключатели `OCR всего кадра + группировка`, `Строгий CSV`, `Разрешить строки только с названием товара`.

Рекомендация: для финального результата держать включенными `OCR всего кадра + группировка` и `Строгий CSV`.
Если CSV получается пустым, временно включить `Разрешить строки только с названием товара` и открыть debug-превью.
