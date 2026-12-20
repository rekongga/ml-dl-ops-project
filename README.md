# Прогнозирование стоимости аренды жилья в Лондоне

## Описание проекта

Проект выполнен в рамках курса ML/DLOps.

Цель проекта состоит в том, чтобы разработать модель машинного обучения для прогнозирования стоимости аренды жилья в Лондоне и организовать процесс её обучения и использования.

## Данные

В проекте используется датасет Inside Airbnb London, размещённый в Yandex Object Storage.
Данные содержат информацию о местоположении жилья, типе недвижимости, количестве комнат, вместимости и условиях аренды.

Целевая переменная `price` обозначает стоимость аренды за ночь.

Для разделения данных по времени используется столбец `snapshot_date`.

| Выборка | Дата снимка | Назначение |
| --- | --- | --- |
| Train | 21 марта 2026 | Обучение модели |
| Validation | 19 июня 2026 | Сравнение моделей и выбор параметров |
| Test | 17 сентября 2026 | Итоговая оценка качества |

## Установка в Windows

В PowerShell из корня репозитория при первом запуске выполнить

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Для доступа нужны переменные окружения `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` с правом чтения объекта `s3://mlops26-course-bucket/prepared/listings.csv`. Ключи выдаёт преподаватель.

- Адрес сервиса: `https://storage.yandexcloud.net`
- Регион: `ru-central1`

## Проверка данных

```powershell
.\.venv\Scripts\python.exe check_s3.py
.\.venv\Scripts\python.exe -m jupyterlab
```

Скрипт загружает CSV в память и выводит код HTTP, размеры таблицы, даты, число дублей и пропусков. При успешном чтении ожидается HTTP 200. Ноутбуки запускаются в ядре Python из .venv.

## Обучение модели в Docker

Для запуска необходим Docker с поддержкой Docker Compose.
Перед запуском задайте переменные окружения `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`.
Остальные параметры подключения к S3 указаны в `compose.yaml` и могут быть изменены через
`S3_ENDPOINT_URL`, `AWS_DEFAULT_REGION`, `S3_BUCKET` и `S3_KEY`.

```bash
docker compose up --build train
```

Сервис `train` загружает данные из S3, обрабатывает признаки, обучает модель и выводит MAE и RMSE.
Обученный Pipeline сохраняется в `/artifacts/model.pkl` в томе `model-data`.
После успешного обучения контейнер завершается с кодом 0.

## Запуск API

Из корня проекта с заданными ключами S3 выполните:

```powershell
docker compose up --build
```

После завершения обучения сервис `api` загрузит модель. В другом терминале из той же папки отправьте запрос:

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@request.json"
```

Пример ответа для квартиры из [request.json](request.json): `{"predicted_price":286.44}`.
Документация доступна по адресу http://127.0.0.1:8000/docs.
Для остановки выполните `docker compose down`. Именованный том сохранится.

## Эксперименты MLflow

Запустите `03_mlflow.ipynb` из корня проекта в Jupyter с доступом к S3.
Для двух значений `min_samples_leaf` сохраняются параметры, метрики и обученные Pipeline.
База `mlflow.db` и артефакты `mlruns/` создаются локально. Таблица сравнения сохранена в ноутбуке.

## Структура

- `check_s3.py` проверяет доступ к S3 и структуру CSV.
- `requirements.txt` содержит версии основных зависимостей.
- `.gitignore` и `.dockerignore` задают исключения для Git и контекста сборки Docker.
- `train.py` - скрипт обучения модели.
- `Dockerfile.train` - сборка образа для обучения.
- `requirements-train.txt` - зависимости контейнера обучения.
- `compose.yaml` - конфигурация Docker Compose.
