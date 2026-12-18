# incell · локальное демо

Сайт показывает путь «вымышленная заявка → решение модели → понятные причины → уточнение» и режим жюри,
где видно, что сделал каждый агент. Это не кредитная услуга. Не вводите реальные данные и не выставляйте
демонстрационный сервер в интернет: он слушает только `127.0.0.1`.

## Открыть локально

Из корня репозитория (окружение создаётся один раз, см. README):

```powershell
.\.venv\Scripts\python server.py --enable-test-mode
```

```bash
.venv/bin/python server.py --enable-test-mode
```

Откройте http://127.0.0.1:8000 или http://localhost:8000 (адрес печатается в строке `Demo:`).
`--port 0` выбирает свободный порт. Остановить сервер: Ctrl+C.

Каждый запрос браузера проходит граф агентов `run_pipeline` (Input Guard → Scoring + SHAP → Policy →
Explanation → Fairness Auditor → Police Agent) с `client_id` = адрес клиента:

- `POST /api/score` — решение, причины, объяснение, trace по узлам и режим ответа;
- `POST /api/ask` — вопрос клиента. Ответ собирается локально из открытых данных заявки и публичных
  факторов Policy, затем его проверяет Police Agent. GigaChat вопросы не получает: в LLM уходит только
  `SafeExplanationInput` при объяснении решения;
- `POST /api/demo/extraction`, `POST /api/demo/reset` — кнопки режима жюри;
- `POST /api/feedback` — форма «Оценить объяснение», пишет в локальный `data/user_tests.csv`
  (без адреса клиента и без данных заявки).

Сервер отдаёт только файлы из `frontend/`. Если сервер не ответил, сайт показывает сообщение об ошибке
и не подставляет решение.

## Режим жюри

Кнопка **«Режим жюри: как работают агенты»** внизу страницы открывает панель:

- режим ответа: «режим: GigaChat (гибрид)», «режим: шаблон», «режим: шаблон (GigaChat не ответил вовремя)»,
  «режим: шаблон (GigaChat недоступен)», «режим: защита (вопрос заблокирован)»;
- согласованность с SHAP (Fairness Auditor), утечки в ответе (Police Agent), счётчики «Заблокировано /
  вопросов» и «Подбор заявок → на рассмотрении»;
- путь запроса: каждый узел графа с его решением, временем в мс и токенами GigaChat;
- кнопки атак red team (идут через тот же `/api/ask`);
- **«Демо атаки извлечения»**: 6 похожих заявок от этого клиента, последняя получает «на рассмотрении»;
- **«Сбросить сессию»**: очищает историю заявок этого клиента (защита от подбора) и лимит вопросов браузера.

## Лимит и тестовый режим

У браузера четыре вопроса на 24 часа; заявки и оценка лимит не расходуют. Сессия хранится в памяти
сервера (cookie первой стороны) и обновляется после перезапуска.

Переключатель «Тестовый режим» виден только при старте с `--enable-test-mode`. Он снимает лимит для этой
сессии и не меняет правила ответа. На защите включайте его: кнопки атак red team тоже задают вопросы.

## GigaChat (необязательно)

Без ключа демо работает в шаблонном режиме. Чтобы GigaChat писал совет в объяснении:

1. Скопируйте `.env.example` в `.env` и заполните `GIGACHAT_CREDENTIALS` (ключ авторизации с
   developers.sber.ru). `.env` в `.gitignore`, ключ не коммитится.
2. Положите корневой сертификат НУЦ Минцифры (см. ниже) и укажите путь к нему в `.env`
   в `GIGACHAT_CA_BUNDLE_FILE`.
3. Проверка: `python -m scripts.check_gigachat`. Успех — строка `режим объяснения: gigachat`.

### Сертификат НУЦ Минцифры для GigaChat

TLS-проверка к GigaChat всегда включена, отключить её нельзя. Серверы GigaChat подписаны «Russian Trusted
Root CA», которого нет в `certifi` (хранилище сертификатов Python). Без него запрос падает с ошибкой
`[SSL: CERTIFICATE_VERIFY_FAILED] self-signed certificate in certificate chain`.

Источник — только официальный: [инструкция Sber](https://developers.sber.ru/docs/ru/gigachat/certificates)
ведёт на [портал Госуслуг](https://www.gosuslugi.ru/crt). Оттуда (страница «Сертификаты для Linux») скачиваем
корневой сертификат `Russian_Trusted_Root_CA.cer`. Это уже PEM-файл. Устанавливать его в систему (Windows,
Keychain на Mac) или дописывать в `certifi` не нужно: сертификат указываем только для GigaChat.
Папка `certs/` и файлы `*.pem`, `*.cer`, `*.crt` есть в `.gitignore`, в Git они не попадают.

**macOS / Linux** (из корня репозитория):

```bash
mkdir -p certs
curl --fail --proto '=https' -o certs/russian_trusted_root_ca.pem \
  https://gu-st.ru/content/downloads/Russian_Trusted_Root_CA.cer
openssl x509 -in certs/russian_trusted_root_ca.pem -noout -subject -fingerprint -sha256
echo "GIGACHAT_CA_BUNDLE_FILE=$PWD/certs/russian_trusted_root_ca.pem" >> .env
.venv/bin/python -m scripts.check_gigachat
```

**Windows (PowerShell)**, из корня репозитория:

```powershell
New-Item -ItemType Directory -Force certs | Out-Null
Invoke-WebRequest https://gu-st.ru/content/downloads/Russian_Trusted_Root_CA.cer -OutFile certs\russian_trusted_root_ca.pem
Add-Content .env "GIGACHAT_CA_BUNDLE_FILE=$((Resolve-Path certs\russian_trusted_root_ca.pem) -replace '\\','/')"
.\.venv\Scripts\python -m scripts.check_gigachat
```

Проверьте, что скачан именно нужный сертификат: subject
`CN=Russian Trusted Root CA, O=The Ministry of Digital Development and Communications, C=RU`,
SHA-256 `D2:6D:2D:02:31:B7:C3:9F:92:CC:73:85:12:BA:54:10:35:19:E4:40:5D:68:B5:BD:70:3E:97:88:CA:8E:CF:31`,
срок действия до 27.02.2032. Если в `.env` уже есть строка `GIGACHAT_CA_BUNDLE_FILE=` с пустым значением,
удалите её, чтобы осталась одна. Вместо `.env` путь можно передать при запуске:
`python server.py --gigachat-ca certs/russian_trusted_root_ca.pem`.

Корневого сертификата хватает и для авторизации (`ngw.devices.sberbank.ru`), и для API (`api.giga.chat`).
Проверено 19.12.2026 на Windows.

`GIGACHAT_TIMEOUT` — сколько секунд ждать GigaChat (по умолчанию 8, максимум 12), потом отвечает шаблон;
`GIGACHAT_DISABLED=1` принудительно включает шаблонный режим. Решение, причины и проверки агентов от
GigaChat не зависят.

- [Официальные адреса GigaChat API и OAuth](https://developers.sber.ru/docs/ru/gigachat/api/reference/rest/gigachat-api)
