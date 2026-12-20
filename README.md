# Прогнозирование стоимости аренды жилья в Лондоне

## Описание проекта

Проект выполнен в рамках курса ML/DLOps.

Модель оценивает цену за ночь по расположению и характеристикам жилья. На сентябрьской выборке MAE случайного леса составила 87,00, RMSE составила 372,68.

Результаты можно посмотреть в ноутбуках без запуска кода:

1. [Подготовка данных и обучение](01_training.ipynb)
2. [Сохранение и загрузка Pipeline](02_pipeline.ipynb)
3. [Сравнение экспериментов в MLflow](03_mlflow.ipynb)
4. [Статистическое сравнение моделей](04_statistics.ipynb)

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

Для локального запуска нужны Python 3.12 и PowerShell. Выполните команды из корня репозитория:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

## Доступ к данным

Для обучения нужны учебные ключи с правом чтения `s3://mlops26-course-bucket/prepared/listings.csv`.
Введите их в том же окне PowerShell, из которого будете запускать Jupyter или Docker Compose.
Для тестов и просмотра готовых прогнозов в Streamlit ключи не нужны.

```powershell
$env:AWS_ACCESS_KEY_ID = Read-Host "KEY_ID"
$secret = Read-Host "ACCESS_KEY" -AsSecureString
$env:AWS_SECRET_ACCESS_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
$env:S3_ENDPOINT_URL = "https://storage.yandexcloud.net"
$env:AWS_DEFAULT_REGION = "ru-central1"
$env:S3_BUCKET = "mlops26-course-bucket"
$env:S3_KEY = "prepared/listings.csv"
```

## Проверка данных

```powershell
.\.venv\Scripts\python.exe check_s3.py
.\.venv\Scripts\python.exe -m jupyterlab
```

Скрипт загружает CSV в память и выводит код HTTP, размеры таблицы, даты, число дублей и пропусков. При успешном чтении ожидается HTTP 200. Ноутбуки запускаются в ядре Python из .venv.

В Jupyter выберите ядро из `.venv` и выполните ячейки сверху вниз. Ноутбук `02_pipeline.ipynb` создаёт локальный `model.pkl`. Docker сохраняет свою копию в отдельном томе.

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

## Тесты

Из корня проекта выполните `pytest` в активированном окружении или запустите напрямую:

```powershell
.\.venv\Scripts\pytest.exe
```

Тесты используют небольшую таблицу, имитацию ответа S3 и FastAPI TestClient.
Доступ к бакету и запущенные контейнеры не требуются.
При каждом `push` и `pull_request` GitHub Actions устанавливает зависимости и запускает `pytest` на Python 3.12.

## Сравнение прогнозов в Streamlit

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

В активированном окружении достаточно `streamlit run app.py`.
При запуске открываются прогнозы за июнь и сентябрь 2026 года из папки `examples`.
Для сравнения своих данных загрузите один или два CSV в UTF-8 с заголовками и выберите столбец с прогнозом.
Поддерживаются запятая, точка с запятой и табуляция. Для просмотра не нужны S3 и Docker.

Чтобы заново получить примеры, сохраните `model.pkl` из `02_pipeline.ipynb` и выполните
`.\.venv\Scripts\python.exe export_predictions.py` с заданными параметрами S3.

## Сравнение моделей

В `04_statistics.ipynb` сравниваются абсолютные ошибки двух вариантов случайного леса на одних и тех же объявлениях. Для разности MAE рассчитаны 95% доверительный интервал и двустороннее p-значение методом парного bootstrap. Запуск из корня проекта с доступом к S3.

## Структура

- `check_s3.py` проверяет доступ к S3 и структуру CSV.
- `requirements.txt` содержит версии основных зависимостей.
- `.gitignore` и `.dockerignore` задают исключения для Git и контекста сборки Docker.
- `train.py` - скрипт обучения модели.
- `Dockerfile.train` - сборка образа для обучения.
- `requirements-train.txt` - зависимости контейнера обучения.
- `compose.yaml` - конфигурация Docker Compose.
- `api.py`, `Dockerfile.api`, `requirements-api.txt` - сервис предсказаний и его окружение.
- `request.json` - пример запроса к API.
- `tests/`, `requirements-tests.txt`, `.github/workflows/tests.yml` - тесты, зависимости и автоматический запуск.
- `app.py`, `export_predictions.py`, `examples/` - дашборд, выгрузка и примеры прогнозов.
