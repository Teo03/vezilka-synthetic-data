"""
vezilka-synthetic-data
======================

Генерирање на македонски синтетички податоци.

Проширен Knowledge Graph со:
- Компании и организации
- Универзитети и факултети
- Историски личности
- Културни настани и фестивали
- Туристички локации
- Традиционална храна и производи
"""

import pandas as pd
import numpy as np
import networkx as nx
from rdflib import Graph, Namespace, Literal, URIRef
from rdflib.namespace import RDF, RDFS, XSD, OWL
from sdv.single_table import GaussianCopulaSynthesizer, CTGANSynthesizer
from sdv.metadata import SingleTableMetadata
from openai import OpenAI
import json
import random
import time
import os
import argparse
from datetime import datetime

# =============================================================================
# ПАРСИРАЊЕ НА АРГУМЕНТИ
# =============================================================================
def parse_arguments():
    parser = argparse.ArgumentParser(
        description="vezilka-synthetic-data - Генерирање на македонски синтетички податоци",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="openai/gpt-oss-20b",
        help="ID на моделот за користење (пр. openai/gpt-oss-20b, mistral-7b, llama-3-8b)"
    )
    parser.add_argument(
        "--samples", "-n",
        type=int,
        default=500,
        help="Број на примероци за генерирање во табуларниот dataset"
    )
    parser.add_argument(
        "--synthetic-samples", "-s",
        type=int,
        default=200,
        help="Број на синтетички записи за генерирање со SDV"
    )
    parser.add_argument(
        "--kg-persons", "-k",
        type=int,
        default=50,
        help="Број на лица во Knowledge Graph"
    )
    parser.add_argument(
        "--verbalize-samples", "-v",
        type=int,
        default=30,
        help="Број на примероци за вербализација"
    )
    parser.add_argument(
        "--qa-pairs", "-q",
        type=int,
        default=15,
        help="Број на QA парови за генерирање"
    )
    parser.add_argument(
        "--ner-per-category", "-e",
        type=int,
        default=8,
        help="Број на NER реченици по категорија"
    )
    parser.add_argument(
        "--base-url", "-u",
        type=str,
        default="http://127.0.0.1:1234/v1",
        help="Base URL за LLM API (OpenAI-компатибилен)"
    )
    return parser.parse_args()

args = parse_arguments()

# =============================================================================
# КОНФИГУРАЦИЈА
# =============================================================================
API_BASE_URL = args.base_url
MODEL_ID = args.model

# Извлечи кратко име на моделот за тагирање
model_short_name = MODEL_ID.split("/")[-1].replace("-", "_")[:20]
RUN_NAME = f"run_{model_short_name}_n{args.samples}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
OUTPUT_DIR = f"runs/{RUN_NAME}"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Зачувај конфигурација
config = {
    "model_id": MODEL_ID,
    "model_short_name": model_short_name,
    "samples": args.samples,
    "synthetic_samples": args.synthetic_samples,
    "kg_persons": args.kg_persons,
    "verbalize_samples": args.verbalize_samples,
    "qa_pairs": args.qa_pairs,
    "ner_per_category": args.ner_per_category,
    "base_url": API_BASE_URL,
    "run_name": RUN_NAME,
    "timestamp": datetime.now().isoformat()
}
with open(f"{OUTPUT_DIR}/config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

print("=" * 70)
print("vezilka-synthetic-data")
print(f"Модел: {MODEL_ID}")
print(f"Примероци: {args.samples} (табуларни), {args.synthetic_samples} (синтетички)")
print(f"Output: {OUTPUT_DIR}")
print("=" * 70)

# =============================================================================
# ПРОВЕРКА НА LLM API КОНЕКЦИЈА
# =============================================================================
print("\n[0] ПРОВЕРКА НА LLM API КОНЕКЦИЈА")
print("-" * 50)

import urllib.request
import urllib.error

try:
    models_url = API_BASE_URL.rstrip("/") + "/models"
    req = urllib.request.Request(models_url, headers={"Authorization": "Bearer not-needed"})
    with urllib.request.urlopen(req, timeout=10) as response:
        print(f"✓ LLM API конекција: OK")
        print(f"  URL: {API_BASE_URL}")
        print(f"  Модел: {MODEL_ID}")
except urllib.error.URLError as e:
    print(f"✗ Грешка при конекција со LLM API: {e.reason}")
    print(f"\nНе може да се поврзе со LLM API. Проверете дали серверот работи.")
    print(f"  URL: {API_BASE_URL}")
    print(f"  Модел: {MODEL_ID}")
    import sys
    sys.exit(1)
except Exception as e:
    print(f"✗ Грешка при конекција со LLM API: {e}")
    print(f"\nНе може да се поврзе со LLM API. Проверете дали серверот работи.")
    print(f"  URL: {API_BASE_URL}")
    print(f"  Модел: {MODEL_ID}")
    import sys
    sys.exit(1)

client = OpenAI(base_url=API_BASE_URL, api_key="not-needed")

# Timing tracking
run_timing = {
    "start": datetime.now().isoformat(),
    "phases": {}
}
total_start = time.time()

# =============================================================================
# УВОЗ НА ПОДАТОЦИ
# =============================================================================
from data import (
    MACEDONIAN_NAMES,
    MACEDONIAN_SURNAMES,
    MACEDONIAN_CITIES,
    MACEDONIAN_COMPANIES,
    MACEDONIAN_UNIVERSITIES,
    MACEDONIAN_FACULTIES,
    MACEDONIAN_HISTORICAL,
    MACEDONIAN_EVENTS,
    MACEDONIAN_LANDMARKS,
    MACEDONIAN_FOOD,
    MACEDONIAN_OCCUPATIONS,
    INDUSTRIES,
)

# =============================================================================
# КРЕИРАЊЕ НА ПРОШИРЕН KNOWLEDGE GRAPH
# =============================================================================
print("\n[1] КРЕИРАЊЕ НА ПРОШИРЕН KNOWLEDGE GRAPH")
print("-" * 50)
phase1_start = time.time()

def create_enhanced_macedonian_kg(n_persons=50):
    """Креирај проширен Knowledge Graph."""
    g = Graph()
    MK = Namespace("http://vezilka.mk/")
    g.bind("mk", MK)
    g.bind("owl", OWL)

    # Дефинирај класи
    classes = ["Град", "Лице", "Компанија", "Универзитет", "Факултет",
               "ИсторискаЛичност", "Настан", "Локација", "Храна", "Производ"]
    for cls in classes:
        g.add((MK[cls], RDF.type, OWL.Class))

    # Додај градови
    for city, info in MACEDONIAN_CITIES.items():
        city_uri = MK[city.replace(" ", "_")]
        g.add((city_uri, RDF.type, MK.Град))
        g.add((city_uri, MK.име, Literal(city, lang="mk")))
        g.add((city_uri, MK.регион, Literal(info["регион"], lang="mk")))
        g.add((city_uri, MK.население, Literal(info["население"], datatype=XSD.integer)))
        g.add((city_uri, MK.типГрад, Literal(info["тип"], lang="mk")))

    # Додај компании
    for comp in MACEDONIAN_COMPANIES:
        comp_uri = MK[comp["име"].replace(" ", "_")]
        g.add((comp_uri, RDF.type, MK.Компанија))
        g.add((comp_uri, MK.име, Literal(comp["име"], lang="mk")))
        g.add((comp_uri, MK.индустрија, Literal(comp["индустрија"], lang="mk")))
        g.add((comp_uri, MK.седиште, MK[comp["град"].replace(" ", "_")]))
        g.add((comp_uri, MK.вработени, Literal(comp["вработени"], datatype=XSD.integer)))

    # Додај универзитети
    for uni in MACEDONIAN_UNIVERSITIES:
        uni_uri = MK[uni["име"]]
        g.add((uni_uri, RDF.type, MK.Универзитет))
        g.add((uni_uri, MK.кратенка, Literal(uni["име"], lang="mk")))
        g.add((uni_uri, MK.полноИме, Literal(uni["полно_име"], lang="mk")))
        g.add((uni_uri, MK.седиште, MK[uni["град"].replace(" ", "_")]))
        g.add((uni_uri, MK.основан, Literal(uni["основан"], datatype=XSD.integer)))

    # Додај историски личности
    for person in MACEDONIAN_HISTORICAL:
        person_uri = MK[person["име"].replace(" ", "_")]
        g.add((person_uri, RDF.type, MK.ИсторискаЛичност))
        g.add((person_uri, MK.име, Literal(person["име"], lang="mk")))
        g.add((person_uri, MK.период, Literal(person["период"])))
        g.add((person_uri, MK.улога, Literal(person["улога"], lang="mk")))
        g.add((person_uri, MK.значење, Literal(person["значење"], lang="mk")))

    # Додај настани
    for event in MACEDONIAN_EVENTS:
        event_uri = MK[event["име"].replace(" ", "_")]
        g.add((event_uri, RDF.type, MK.Настан))
        g.add((event_uri, MK.име, Literal(event["име"], lang="mk")))
        g.add((event_uri, MK.типНастан, Literal(event["тип"], lang="mk")))
        g.add((event_uri, MK.локација, MK[event["град"].replace(" ", "_")]))
        g.add((event_uri, MK.период, Literal(event["месец"], lang="mk")))

    # Додај локации
    for loc in MACEDONIAN_LANDMARKS:
        loc_uri = MK[loc["име"].replace(" ", "_")]
        g.add((loc_uri, RDF.type, MK.Локација))
        g.add((loc_uri, MK.име, Literal(loc["име"], lang="mk")))
        g.add((loc_uri, MK.типЛокација, Literal(loc["тип"], lang="mk")))
        g.add((loc_uri, MK.блискуГрад, MK[loc["град"].replace(" ", "_")]))
        g.add((loc_uri, MK.УНЕСКО, Literal(loc["УНЕСКО"], datatype=XSD.boolean)))

    # Додај храна
    for food in MACEDONIAN_FOOD:
        food_uri = MK[food["име"].replace(" ", "_")]
        g.add((food_uri, RDF.type, MK.Храна))
        g.add((food_uri, MK.име, Literal(food["име"], lang="mk")))
        g.add((food_uri, MK.типХрана, Literal(food["тип"], lang="mk")))
        g.add((food_uri, MK.регион, Literal(food["регион"], lang="mk")))
        g.add((food_uri, MK.состојки, Literal(food["состојки"], lang="mk")))

    # Додај лица со релации
    persons = []
    for i in range(n_persons):
        gender = random.choice(["машки", "женски"])
        name = random.choice(MACEDONIAN_NAMES[gender])
        surname = random.choice(MACEDONIAN_SURNAMES)
        if gender == "женски" and surname.endswith("ски"):
            surname = surname[:-2] + "ска"

        person_id = f"Лице_{i+1:03d}"
        persons.append(person_id)
        person_uri = MK[person_id]

        city = random.choice(list(MACEDONIAN_CITIES.keys()))
        occupation = random.choice(MACEDONIAN_OCCUPATIONS)
        age = random.randint(22, 65)

        g.add((person_uri, RDF.type, MK.Лице))
        g.add((person_uri, MK.име, Literal(name, lang="mk")))
        g.add((person_uri, MK.презиме, Literal(surname, lang="mk")))
        g.add((person_uri, MK.пол, Literal(gender, lang="mk")))
        g.add((person_uri, MK.години, Literal(age, datatype=XSD.integer)))
        g.add((person_uri, MK.живееВо, MK[city.replace(" ", "_")]))
        g.add((person_uri, MK.занимање, Literal(occupation, lang="mk")))

        # Релации со компании (некои работат)
        if random.random() > 0.4:
            company = random.choice(MACEDONIAN_COMPANIES)
            g.add((person_uri, MK.работиВо, MK[company["име"].replace(" ", "_")]))

        # Релации со универзитети (некои студирале)
        if random.random() > 0.5:
            uni = random.choice(MACEDONIAN_UNIVERSITIES)
            g.add((person_uri, MK.студиралНа, MK[uni["име"]]))

        # Релации со храна (омилена)
        fav_food = random.choice(MACEDONIAN_FOOD)
        g.add((person_uri, MK.омиленаХрана, MK[fav_food["име"].replace(" ", "_")]))

        # Посетил локации
        if random.random() > 0.3:
            loc = random.choice(MACEDONIAN_LANDMARKS)
            g.add((person_uri, MK.посетил, MK[loc["име"].replace(" ", "_")]))

    return g

kg = create_enhanced_macedonian_kg(n_persons=args.kg_persons)
print(f"✓ Креиран проширен Knowledge Graph со {len(kg)} тројки (лица: {args.kg_persons})")

kg.serialize(f"{OUTPUT_DIR}/enhanced_kg.ttl", format="turtle")
print(f"✓ Зачуван во: {OUTPUT_DIR}/enhanced_kg.ttl")
run_timing["phases"]["1_knowledge_graph"] = round(time.time() - phase1_start, 2)

# =============================================================================
# LLM ВЕРБАЛИЗАЦИЈА
# =============================================================================
print("\n[2] ВЕРБАЛИЗАЦИЈА СО LLM")
print("-" * 50)
phase2_start = time.time()

def verbalize_kg_enhanced(g, n_samples=30):
    """Вербализирај KG тројки со LLM."""
    MK = Namespace("http://vezilka.mk/")

    # Извлечи интересни тројки
    interesting_predicates = [
        "работиВо", "студиралНа", "живееВо", "посетил", "омиленаХрана",
        "седиште", "индустрија", "локација", "УНЕСКО", "улога", "значење"
    ]

    triples = []
    for s, p, o in g:
        pred = str(p).split("/")[-1]
        if pred in interesting_predicates:
            subj = str(s).split("/")[-1].replace("_", " ")
            obj = str(o).split("/")[-1].replace("_", " ") if "/" in str(o) else str(o)
            triples.append((subj, pred, obj))

    random.shuffle(triples)
    triples = triples[:n_samples]

    prompt = f"""Претвори ги овие тројки од knowledge graph во природни реченици на македонски јазик.
Секоја тројка има формат: (субјект, релација, објект)

Тројки:
"""
    for s, p, o in triples[:15]:
        prompt += f"- ({s}, {p}, {o})\n"

    prompt += "\nНапиши природни реченици (една по ред), без нумерација:"

    try:
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=800,
            temperature=0.7
        )
        sentences = [s.strip() for s in response.choices[0].message.content.strip().split("\n") if s.strip()]
        return sentences
    except Exception as e:
        print(f"Грешка: {e}")
        return []

print(f"\nВербализација ({args.verbalize_samples} примероци)...")
verbalized = verbalize_kg_enhanced(kg, n_samples=args.verbalize_samples)
print(f"✓ Генерирани {len(verbalized)} реченици")

for sent in verbalized[:10]:
    print(f"  • {sent}")

with open(f"{OUTPUT_DIR}/kg_verbalized.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(verbalized))
run_timing["phases"]["2_verbalization"] = round(time.time() - phase2_start, 2)

# =============================================================================
# ГЕНЕРИРАЊЕ НА ТАБУЛАРНИ ПОДАТОЦИ
# =============================================================================
print("\n[3] ГЕНЕРИРАЊЕ НА ПРОШИРЕНИ ТАБУЛАРНИ ПОДАТОЦИ")
print("-" * 50)
phase3_start = time.time()

def create_enhanced_dataset(n_samples=500):
    """Креирај проширен dataset со повеќе атрибути."""
    np.random.seed(42)

    data = []
    for i in range(n_samples):
        gender = random.choice(["машки", "женски"])
        name = random.choice(MACEDONIAN_NAMES[gender])
        surname = random.choice(MACEDONIAN_SURNAMES)
        if gender == "женски" and surname.endswith("ски"):
            surname = surname[:-2] + "ска"

        city = random.choice(list(MACEDONIAN_CITIES.keys()))
        city_info = MACEDONIAN_CITIES[city]
        occupation = random.choice(MACEDONIAN_OCCUPATIONS)
        industry = random.choice(INDUSTRIES)
        age = np.random.randint(22, 65)

        # Образование
        education = random.choices(
            ["Средно", "Високо", "Магистер", "Доктор"],
            weights=[0.3, 0.45, 0.2, 0.05]
        )[0]

        # Плата базирана на повеќе фактори
        base_salary = 35000
        if occupation in ["Програмер", "Лекар", "Адвокат", "Менаџер"]:
            base_salary = 55000
        elif occupation in ["Инженер", "Архитект", "Банкар"]:
            base_salary = 45000

        if education == "Магистер":
            base_salary *= 1.2
        elif education == "Доктор":
            base_salary *= 1.4

        if city == "Скопје":
            base_salary *= 1.15

        salary = int(base_salary * np.random.uniform(0.8, 1.3))

        # Компанија (можеби)
        company = random.choice(MACEDONIAN_COMPANIES + [None, None, None])
        company_name = company["име"] if company else "Самовработен"

        # Универзитет
        uni = random.choice(MACEDONIAN_UNIVERSITIES) if education != "Средно" else None
        uni_name = uni["име"] if uni else "/"

        data.append({
            "id": f"MK{i+1:05d}",
            "име": name,
            "презиме": surname,
            "пол": gender,
            "години": age,
            "град": city,
            "регион": city_info["регион"],
            "занимање": occupation,
            "индустрија": industry,
            "образование": education,
            "универзитет": uni_name,
            "компанија": company_name,
            "плата_МКД": salary,
            "искуство_години": max(0, age - 22 - random.randint(0, 5)),
            "активен": random.choices([True, False], weights=[0.85, 0.15])[0]
        })

    return pd.DataFrame(data)

# Креирај dataset
original_df = create_enhanced_dataset(args.samples)
print(f"✓ Креиран dataset: {original_df.shape}")
print(f"\nКолони: {list(original_df.columns)}")
print(f"\nПримерок:")
print(original_df.head(10).to_string(index=False))

original_df.to_csv(f"{OUTPUT_DIR}/original_data.csv", index=False, encoding="utf-8")

# SDV синтеза
print("\n--- SDV Синтеза (Gaussian Copula) ---")
metadata = SingleTableMetadata()
metadata.detect_from_dataframe(original_df)
metadata.update_column(column_name="id", sdtype="id")

for col in ["име", "презиме", "пол", "град", "регион", "занимање",
            "индустрија", "образование", "универзитет", "компанија"]:
    metadata.update_column(column_name=col, sdtype="categorical")
metadata.update_column(column_name="активен", sdtype="boolean")

synthesizer = GaussianCopulaSynthesizer(metadata)
synthesizer.fit(original_df)
synthetic_df = synthesizer.sample(num_rows=args.synthetic_samples)

print(f"✓ Генерирани {len(synthetic_df)} синтетички записи")
synthetic_df.to_csv(f"{OUTPUT_DIR}/synthetic_gc.csv", index=False, encoding="utf-8")

# Евалуација
from sdv.evaluation.single_table import evaluate_quality
quality = evaluate_quality(original_df, synthetic_df, metadata)
print(f"✓ Квалитет: {quality.get_score():.2%}")
run_timing["phases"]["3_tabular_sdv"] = round(time.time() - phase3_start, 2)

# =============================================================================
# LLM ГЕНЕРИРАЊЕ НА ТЕКСТОВИ ЗА NER/RE
# =============================================================================
print("\n[4] LLM ГЕНЕРИРАЊЕ НА ТЕКСТОВИ ЗА NER/RE")
print("-" * 50)
phase4_start = time.time()

BATCH_SIZE = 15  # Реченици по барање

def generate_diverse_texts_batch(category, batch_size=15):
    """Генерирај една серија текстови за специфична категорија."""
    prompts = {
        "компании": f"""Генерирај {batch_size} реченици на македонски за луѓе кои работат во македонски компании.
Вклучи: име на лице, компанија, позиција, град.
Компании: Алкалоид, Макпетрол, ЕВН, Тиквеш, Витаминка, Сеавус, Комерцијална Банка.
Пример: Марко Петровски работи како инженер во Алкалоид во Скопје.""",

        "образование": f"""Генерирај {batch_size} реченици на македонски за студенти и академци.
Вклучи: име, универзитет/факултет, област на студии, град.
Универзитети: УКИМ, УКЛО, УГД, ФИНКИ, Правен факултет.
Пример: Ана Стојановска дипломираше на ФИНКИ при УКИМ во Скопје.""",

        "туризам": f"""Генерирај {batch_size} реченици на македонски за туристички места во Македонија.
Вклучи: локација, тип (езеро, планина, манастир), активност.
Места: Охридско езеро, Матка, Маврово, Пелистер, Св. Наум, Стоби.
Пример: Семејството Илиевски го посети Охридското езеро минатото лето.""",

        "настани": f"""Генерирај {batch_size} реченици на македонски за културни настани и фестивали.
Вклучи: име на настан, учесник, локација, активност.
Настани: Охридско лето, Струшки вечери, Вевчански карневал, Галичка свадба.
Пример: Поетесата Елена Димитровска настапи на Струшките вечери на поезијата.""",

        "историја": f"""Генерирај {batch_size} реченици на македонски за историски личности и настани.
Личности: Гоце Делчев, Даме Груев, Крсте Мисирков, Блаже Конески, Цар Самоил.
Пример: Гоце Делчев е еден од најзначајните македонски револуционери."""
    }

    prompt = prompts.get(category, prompts["компании"])
    prompt += f"\n\nГенерирај {batch_size} различни реченици (без нумерација):"

    try:
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1500,
            temperature=0.8
        )
        sentences = [s.strip() for s in response.choices[0].message.content.strip().split("\n")
                    if s.strip() and not s.strip()[0].isdigit()]
        return sentences
    except Exception as e:
        print(f"    ✗ Грешка: {e}")
        return []

all_texts = []
categories = ["компании", "образование", "туризам", "настани", "историја"]

for cat in categories:
    print(f"\n  Генерирање: {cat}...")
    cat_texts = []
    batches_needed = (args.ner_per_category + BATCH_SIZE - 1) // BATCH_SIZE

    for batch_num in range(batches_needed):
        texts = generate_diverse_texts_batch(cat, batch_size=BATCH_SIZE)
        cat_texts.extend(texts)
        print(f"    серија {batch_num + 1}/{batches_needed}: +{len(texts)} реченици")

        if len(cat_texts) >= args.ner_per_category:
            break
        time.sleep(0.5)

    # Земи точно онолку колку што треба
    cat_texts = cat_texts[:args.ner_per_category]
    all_texts.extend(cat_texts)
    print(f"    ✓ Вкупно: {len(cat_texts)} реченици")

print(f"\n✓ Вкупно генерирани: {len(all_texts)} реченици")

# Прикажи примери од секоја категорија
print("\nПримери:")
for text in all_texts[:15]:
    print(f"  • {text}")

with open(f"{OUTPUT_DIR}/ner_training_texts.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(all_texts))
run_timing["phases"]["4_ner_texts"] = round(time.time() - phase4_start, 2)

# =============================================================================
# ГЕНЕРИРАЊЕ НА QA ПАРОВИ
# =============================================================================
print("\n[5] ГЕНЕРИРАЊЕ НА QA ПАРОВИ ОД KG")
print("-" * 50)
phase5_start = time.time()

def generate_qa_pairs(n=15):
    """Генерирај прашања и одговори базирани на KG."""
    prompt = f"""Генерирај {n} парови прашање-одговор на македонски јазик за Македонија.
Темите треба да вклучуваат: географија, историја, култура, храна, компании, универзитети.

Формат:
П: [прашање]
О: [краток одговор]

Пример:
П: Кој е најголемиот град во Македонија?
О: Скопје е главниот и најголем град во Северна Македонија.

П: Што е Охридското езеро?
О: Охридското езеро е едно од најстарите езера во Европа, заштитено од УНЕСКО.

Генерирај {n} нови QA парови:"""

    try:
        response = client.chat.completions.create(
            model=MODEL_ID,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1500,
            temperature=0.7
        )

        text = response.choices[0].message.content
        qa_pairs = []
        lines = text.strip().split("\n")

        current_q = None
        for line in lines:
            line = line.strip()
            if line.startswith("П:"):
                current_q = line[2:].strip()
            elif line.startswith("О:") and current_q:
                qa_pairs.append({"question": current_q, "answer": line[2:].strip()})
                current_q = None

        return qa_pairs
    except Exception as e:
        print(f"Грешка: {e}")
        return []

print(f"Генерирање на QA парови ({args.qa_pairs})...")
qa_pairs = generate_qa_pairs(args.qa_pairs)

print(f"✓ Генерирани {len(qa_pairs)} QA парови")
print("\nПримери:")
for qa in qa_pairs[:5]:
    print(f"  П: {qa['question']}")
    print(f"  О: {qa['answer']}\n")

# Зачувај како JSON
with open(f"{OUTPUT_DIR}/qa_pairs.json", "w", encoding="utf-8") as f:
    json.dump(qa_pairs, f, ensure_ascii=False, indent=2)
run_timing["phases"]["5_qa_pairs"] = round(time.time() - phase5_start, 2)

# Финализирај timing
run_timing["end"] = datetime.now().isoformat()
run_timing["total_seconds"] = round(time.time() - total_start, 2)

# Зачувај timing
with open(f"{OUTPUT_DIR}/timing.json", "w", encoding="utf-8") as f:
    json.dump(run_timing, f, ensure_ascii=False, indent=2)

# =============================================================================
# РЕЗИМЕ
# =============================================================================
print("\n" + "=" * 70)
print(f"РЕЗИМЕ - {RUN_NAME}")
print("=" * 70)

# Листа на фајлови
import glob as glob_module
files = glob_module.glob(f"{OUTPUT_DIR}/*")
print("\nГенерирани фајлови:")
for f in sorted(files):
    size = os.path.getsize(f)
    print(f"  • {os.path.basename(f):30} ({size:,} bytes)")

def format_time(seconds):
    """Форматирај време во читлив формат."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}m {secs:.1f}s"

print(f"""
Конфигурација:
  - Модел: {MODEL_ID}
  - Base URL: {API_BASE_URL}

Статистика:
  - Knowledge Graph: {len(kg)} тројки (лица: {args.kg_persons})
  - Оригинални податоци: {len(original_df)} записи
  - Синтетички податоци: {len(synthetic_df)} записи
  - Квалитет на синтеза: {quality.get_score():.2%}
  - NER текстови: {len(all_texts)}
  - QA парови: {len(qa_pairs)}

Времетраење по фази:
  - [1] Knowledge Graph:  {format_time(run_timing['phases']['1_knowledge_graph'])}
  - [2] Вербализација:    {format_time(run_timing['phases']['2_verbalization'])}
  - [3] Табуларни/SDV:    {format_time(run_timing['phases']['3_tabular_sdv'])}
  - [4] NER текстови:     {format_time(run_timing['phases']['4_ner_texts'])}
  - [5] QA парови:        {format_time(run_timing['phases']['5_qa_pairs'])}
  ─────────────────────────
  ВКУПНО:                 {format_time(run_timing['total_seconds'])}

Категории во KG:
  - Градови: {len(MACEDONIAN_CITIES)}
  - Компании: {len(MACEDONIAN_COMPANIES)}
  - Универзитети: {len(MACEDONIAN_UNIVERSITIES)}
  - Историски личности: {len(MACEDONIAN_HISTORICAL)}
  - Настани/Фестивали: {len(MACEDONIAN_EVENTS)}
  - Туристички локации: {len(MACEDONIAN_LANDMARKS)}
  - Традиционална храна: {len(MACEDONIAN_FOOD)}
""")
print("=" * 70)
