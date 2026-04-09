# Задание 3 — Векторный индекс базы знаний

Краткое описание индекса, созданного скриптом `scripts/build_index.py` поверх базы знаний `knowledge_base/` (Aetherion Cycle — синтетический корпус из Задания 2).

## Эмбеддинг-модель

| | |
|---|---|
| **Название** | `BAAI/bge-small-en-v1.5` |
| **Репозиторий** | https://huggingface.co/BAAI/bge-small-en-v1.5 |
| **Размер эмбеддинга** | 384 |
| **Бэкенд** | `fastembed` (квантизованный ONNX, CPU-only, без PyTorch) |
| **Язык** | английский (корпус Aetherion Cycle — на английском) |
| **Почему именно эта модель** | Топ MTEB в классе small-моделей, ~133 MB ONNX, холодный старт в секунды, ноль GPU. Для MVP и корпуса из 96 чанков это оптимальный баланс качества и простоты развёртывания. Для production-корпуса QuantumForge (~90k чанков, RU+EN) роадмапом запланирован переход на `BAAI/bge-m3` (см. `Project_template.md`, раздел Задания 1). |

## База знаний

| | |
|---|---|
| **Источник** | `knowledge_base/` — 35 Markdown-документов, сгенерированных скриптом `scripts/build_knowledge_base.py` из сырого лора Star Wars через `terms_map.json` (228 замен) |
| **Домен** | вымышленная вселенная *Aetherion Cycle* (персонажи, планеты, техника, фракции, события) |
| **Количество документов** | **35** (+ вспомогательный `_INDEX.md`, исключён из индексации) |
| **Объём** | ~200–300 слов на документ, всего ~7 000 слов |

## Чанкинг

| | |
|---|---|
| **Splitter** | `langchain_text_splitters.RecursiveCharacterTextSplitter` |
| **`chunk_size`** | 600 символов |
| **`chunk_overlap`** | 80 символов |
| **Сепараторы** | `["\n\n", "\n", ". ", " ", ""]` |
| **Количество чанков в индексе** | **96** |

Средний размер чанка — около 120 слов, что укладывается в рекомендованные заданием 100–300 слов. Перекрытие 80 символов гарантирует, что связные предложения не «рвутся» пополам между соседними чанками.

### Метаданные чанка

У каждого чанка сохраняются:

```json
{
  "source": "19_death_star.md",
  "title": "Void Core",
  "path": "knowledge_base/19_death_star.md",
  "chunk_id": "19_death_star.md::chunk_1",
  "chunk_index": 1
}
```

Этих полей достаточно, чтобы RAG-бот в Задании 4 цитировал источник (`source` + `title`) и при желании приводил точный фрагмент (`chunk_id`).

## Индекс

| | |
|---|---|
| **Тип** | `langchain_community.vectorstores.FAISS` (под капотом — `faiss-cpu`, IndexFlatL2) |
| **Количество векторов** | 96 |
| **Размерность** | 384 |
| **Артефакты на диске** | `faiss_index/index.faiss` (~144 KB), `faiss_index/index.pkl` (~55 KB, docstore + index_to_docstore_id), `faiss_index/index_stats.json`, `faiss_index/sample_queries.md` |
| **Загрузка** | `FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)` |

## Время генерации

Измерения на CPU (Windows 11, Python 3.11) при уже скачанной модели:

| Шаг | Время |
|---|---:|
| Загрузка 35 `.md`-документов | 0.19 с |
| Разбиение на 96 чанков | 0.001 с |
| Инициализация модели + эмбеддинг 96 чанков + построение FAISS + сохранение | 5.87 с |
| **Итого end-to-end** | **6.06 с** |

Первый запуск отдельно занял ~120 с — это разовая загрузка весов ONNX с Hugging Face Hub в локальный кэш (`~/.cache/fastembed/`); при повторных билдах модель поднимается из кэша.

## Пример запроса к индексу

Ниже — реальный результат `similarity_search_with_score(query, k=3)` по построенному индексу (полный лог — в `faiss_index/sample_queries.md`).

### Q: *Who destroyed the first Void Core and how?*

| # | score | source | chunk | фрагмент |
|---|---:|---|---:|---|
| 1 | 0.3822 | `19_death_star.md` | 1 | «The first Void Core was completed shortly before the Siege of Hemera. Its first and only planetary target was Solmaris… the Covenant operatives attacked the station using stolen plans and destroyed it with a single precise shot from an Harrier-V fighter piloted by Kael Drennik.» |
| 2 | 0.4123 | `19_death_star.md` | 2 | «A second Void Core was later constructed in orbit above the forest moon of Myrrhin… the Covenant fleet and a ground strike team combined to destroy both the shield and the station itself.» |
| 3 | 0.4920 | `19_death_star.md` | 0 | «The Void Core was a moon-sized battle station built by the Vantian Dominion, armed with a superlaser capable of destroying an entire planet with a single shot…» |

Все три топ-чанка — именно из статьи про `Void Core`. Ретривер корректно сопоставил запрос с вымышленной сущностью, которой нет в обучающих данных LLM.

### Ещё три проверочных запроса

- **Q: «What is the Synth Flux and how is it detected in living beings?»** — топ-1: `26_the_force.md` chunk 0 (score 0.2551), с упоминанием fluxites и их роли.
- **Q: «Describe the Calderan warrior culture and their armor.»** — топ-1: `32_mandalorian.md` chunk 0 (score 0.3131), описывающий beskar и кодекс Caldera.
- **Q: «Where did Zhul live in exile and who did he train there?»** — топ-1: `16_dagobah.md` chunk 1 (score 0.4952), про обучение Kael Drennik в болотах Ophel.

Все запросы уверенно находят правильные документы. Индекс готов к использованию в RAG-пайплайне Задания 4.

## Как воспроизвести

```bash
python -m venv .venv
source .venv/Scripts/activate    # Windows; на Linux/macOS — .venv/bin/activate
pip install langchain langchain-community faiss-cpu fastembed

python scripts/build_knowledge_base.py   # генерирует knowledge_base/
python scripts/build_index.py            # строит faiss_index/
```

## Что лежит в репозитории по итогам задания

| Путь | Содержимое |
|---|---|
| `scripts/build_index.py` | Скрипт постройки индекса: загрузка → splitting → embeddings → FAISS → сохранение + сэмпл-запросы |
| `faiss_index/index.faiss` | Бинарный FAISS-индекс (96 × 384d) |
| `faiss_index/index.pkl` | Pickle с docstore и маппингом id → chunk_metadata |
| `faiss_index/index_stats.json` | Машинно-читаемая статистика сборки (модель, размеры, тайминги) |
| `faiss_index/sample_queries.md` | Лог 4 запросов с топ-3 найденными чанками |
| `docs/task3_index_readme.md` | Этот документ |
