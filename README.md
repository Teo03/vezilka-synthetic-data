# vezilka-synthetic-data

Алатка за генерирање на македонски синтетички податоци со Knowledge Graph, LLM вербализација и SDV синтеза.

## Опис

Генерира разновидни синтетички податоци на македонски јазик:

- **Knowledge Graph** - RDF граф со македонски ентитети (градови, компании, универзитети, историски личности, настани, локации, храна)
- **Табуларни податоци** - Dataset со лица, демографија, вработување, образование
- **SDV синтеза** - Синтетички записи со Gaussian Copula
- **LLM вербализација** - Природни реченици од KG тројки
- **NER текстови** - Реченици за тренирање на NER модели
- **QA парови** - Прашања и одговори за македонски теми

## Инсталација

```bash
# Креирај виртуелна околина
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# или: .venv\Scripts\activate  # Windows

# Инсталирај зависности
pip install pandas numpy networkx rdflib sdv openai
```

## Употреба

### Основно извршување

```bash
python vezilka.py
```

### Со параметри

```bash
# Различен модел и број на примероци
python vezilka.py --model mistral-7b --samples 1000

# Брз тест со минимални податоци
python vezilka.py -m llama-3-8b -n 100 -s 50 -k 20 -q 5 -e 3

# Целосно генерирање
python vezilka.py -m openai/gpt-4 -n 2000 -s 500 -k 100 -q 30 -e 15
```

## Параметри

| Аргумент | Кратко | Default | Опис |
|----------|--------|---------|------|
| `--model` | `-m` | `openai/gpt-oss-20b` | ID на LLM моделот |
| `--samples` | `-n` | `500` | Број на записи во табуларен dataset |
| `--synthetic-samples` | `-s` | `200` | Број на SDV синтетички записи |
| `--kg-persons` | `-k` | `50` | Број на лица во Knowledge Graph |
| `--verbalize-samples` | `-v` | `30` | Број на примероци за вербализација |
| `--qa-pairs` | `-q` | `15` | Број на QA парови |
| `--ner-per-category` | `-e` | `8` | NER реченици по категорија |
| `--base-url` | `-u` | `http://127.0.0.1:1234/v1` | LLM API URL (OpenAI-компатибилен) |

## Што генерира секој параметар

| Параметар | Излезен фајл | Намена |
|-----------|--------------|--------|
| `-n` | `original_data.csv` | Табуларни податоци (seed за SDV) |
| `-s` | `synthetic_gc.csv` | SDV синтетички табуларни податоци |
| `-e` | `ner_training_texts.txt` | **NER/RE тренирање на модел** |
| `-q` | `qa_pairs.json` | QA тренирање на модел |
| `-v` | `kg_verbalized.txt` | KG вербализација (примери) |
| `-k` | `enhanced_kg.ttl` | Knowledge Graph (RDF) |

### Пример: 1000 NER тренинг текстови

```bash
python vezilka.py -m openai/gpt-oss-20b -e 200
```

Ова генерира 200 реченици × 5 категории = 1000 NER текстови.

## Излезни фајлови

Секое извршување креира директориум во `runs/` со формат:
```
run_{model}_{samples}_{timestamp}/
├── config.json          # Конфигурација на извршувањето
├── enhanced_kg.ttl      # Knowledge Graph (Turtle формат)
├── original_data.csv    # Оригинален табуларен dataset
├── synthetic_gc.csv     # SDV синтетички податоци
├── kg_verbalized.txt    # Вербализирани реченици од KG
├── ner_training_texts.txt   # Текстови за NER тренирање
└── qa_pairs.json        # QA парови (JSON)
```

## Структура на проектот

```
vezilka-synthetic-data/
├── vezilka.py      # Главна скрипта
├── data.py         # Влезни податоци (имиња, градови, компании...)
├── README.md
└── runs/           # Излезни директориуми (gitignored)
```

## Предуслови

- Python 3.8+
- OpenAI-компатибилен API на `localhost:1234` (или друг URL преку `--base-url`)

## Категории на податоци

Дефинирани во `data.py`:

- 15 градови со региони и демографија
- 15 компании со индустрии
- 5 универзитети
- 8 историски личности
- 10 културни настани/фестивали
- 12 туристички локации
- 12 традиционални јадења/пијалоци
- 30 машки + 27 женски имиња
- 25 презимиња
- 25 занимања
