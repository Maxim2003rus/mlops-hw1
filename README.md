# ДЗ 1 · Классификация Iris

HTTP-сервис реализует [базовый REST API Open Inference Protocol v2](https://github.com/kserve/open-inference-protocol/blob/main/specification/protocol/inference_rest.md). Имя модели `iris`, версия `1`, порт `8080`. Расширения и gRPC не используются.

## Запуск

Готовый образ для Linux AMD64 размещается в [GitHub Container Registry](https://github.com/Maxim2003rus/mlops-hw1/pkgs/container/mlops-hw1).

```sh
docker pull --platform linux/amd64 ghcr.io/maxim2003rus/mlops-hw1:latest
docker run --platform linux/amd64 --rm -d --name iris --cpus 4 --memory 1g -p 127.0.0.1:18080:8080 ghcr.io/maxim2003rus/mlops-hw1:latest
curl --retry 10 --retry-all-errors --retry-delay 1 -fsS http://127.0.0.1:18080/v2/health/ready
```

Весовые коэффициенты входят в образ. Для локальной сборки под архитектуру хоста выполните `docker build -t iris-kserve:1 .` и используйте этот тег при запуске без флага `--platform`. Остановка — `docker stop iris`.

## Пример запроса

```sh
curl -sS http://127.0.0.1:18080/v2/models/iris
curl -sS http://127.0.0.1:18080/v2/models/iris/infer \
  -H 'Content-Type: application/json' \
  -d '{"id":"demo","inputs":[{"name":"input","datatype":"FP32","shape":[1,4],"data":[-0.9,1,-1.3,-1.3]}]}'
```

На вход подаётся один вектор признаков в пространстве модели. Для Iris обычный порядок — длина и ширина чашелистика, затем длина и ширина лепестка. Сервер передаёт числа в сеть без дополнительной нормализации. Карточка модели не задаёт преобразование из сантиметров. Выход `output` имеет тип FP32 и форму `[1,3]`. В примере вероятности примерно равны `[0.99076, 0.00681, 0.00243]`, максимальная у класса 0.

| Метод | Путь | Назначение |
|---|---|---|
| GET | `/v2` | Сведения о сервере |
| GET | `/v2/health/live`, `/v2/health/ready` | Состояние сервера |
| GET | `/v2/models/iris` | Сигнатуры входа и выхода |
| GET | `/v2/models/iris/ready` | Готовность модели |
| POST | `/v2/models/iris/infer` | Предсказание |

Для трёх маршрутов модели после `iris` можно добавить `/versions/1`. Допускаются плоский и вложенный массивы данных. Поля `id` и `outputs` необязательны. Ошибки возвращаются в JSON с ключом `error`. Неверный тензор даёт HTTP 400, неизвестная модель или версия — 404, неподдерживаемый метод — 405, тело больше 64 КиБ — 413.

## Модель и зависимости

Использована [Ritual-Net/iris-classification](https://huggingface.co/Ritual-Net/iris-classification/tree/273d867c65e8e5fa5c64c23dcf19738282452beb), лицензия BSD-3-Clause, см. NOTICE. Скрипт `scripts/export.py` проверяет SHA-256 и извлекает веса из ONNX. Сеть 4 → 50 → 50 → 3 использует ReLU после первых двух слоёв и Softmax на выходе. Вход и выход округляются до FP32, внутренние вычисления выполняются с двойной точностью.

В образ добавлен Uvicorn с обязательными зависимостями click и h11. ONNX и NumPy нужны только для повторного экспорта. При буквальной проверке каждого пакета SBOM стоит уточнить учёт транзитивных зависимостей и пакетов базового Python-образа.

## Проверки

При запущенном контейнере выполните из корня проекта

```sh
python3 test_api.py
python3 scripts/load.py
```

Тесты проверяют маршруты, 54 сравнения с ONNX ReferenceEvaluator с абсолютной погрешностью менее 0.000002, 500 случайных входов по метаданным и некорректные запросы. Адрес меняется через `IRIS_HOST=127.0.0.1:18080`. [Результаты нагрузки](REPORT.md).

Для повторной генерации весов и эталонных ответов в Python 3.12 с uv выполните

```sh
uv run --python 3.12 --with onnx==1.19.1 --with numpy==2.5.5 scripts/export.py
```

## Поставка

[GitHub Actions](https://github.com/Maxim2003rus/mlops-hw1/actions/workflows/image.yml) собирает образ, проверяет размер до 1 ГБ и запускает HTTP-тесты. При успешной проверке ветки `main` тот же образ отправляется в GHCR с тегами `sha-<полный SHA коммита>` и `latest`. Для pull request выполняются только сборка и тестирование.
