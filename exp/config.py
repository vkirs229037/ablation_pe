"""Параметры эксперимента: детекция ВПО на EMBER 2024 (feature version 3).

Все содержательные значения взяты из плана эксперимента V2 (дек. 2026).
Данные — официальный EMBER 2024, подвыборка PE (Win32 + Win64 + .NET).
Кодирование признаков (кроме OHE для coff.machine и optional.subsystem)
выполняется пакетом thrember; здесь используются уже векторизованные
файлы X_<subset>.dat и сырые JSONL для метаданных (sha256, метка, family,
family_confidence, file_type, дата).
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- пути
# Каталог с официальными файлами EMBER 2024: сырые *.jsonl и полученные
# thrember X_train.dat / X_test.dat / X_challenge.dat (и y_*.dat).
DATA_DIR = Path(os.environ.get("EMBER2024_DIR", "data/ember2024"))
OUT_DIR = Path("results")

VECTOR_FILE = {s: DATA_DIR / f"X_{s}.dat" for s in ("train", "test", "challenge")}

# Поля сырых JSON-записей EMBER 2024.
SHA256_FIELD = "sha256"
LABEL_FIELD = "label"
FAMILY_FIELD = "family"
FAMILY_CONFIDENCE_FIELD = "family_confidence"
FILE_TYPE_FIELD = "file_type"
PE_TYPES = ("Win32", "Win64", "Dot_Net", ".NET")

# ---------------------------------------------------------------- EMBER 2024
EXPECTED_DIM = 2568            # размерность EMBER feature version 3
EXPECTED_TRAIN_WEEKS = 52      # официальное разбиение EMBER 2024
EXPECTED_TEST_WEEKS = 12
TRAIN_WEEKS = 40               # недели 1-40 — обучение
EARLY_STOP_WEEKS = 6           # недели 41-46 — ранняя остановка
CALIBRATION_WEEKS = 6          # недели 47-52 — подбор порога

# ---------------------------------------------------------------- выборки
TRAIN_WEEK_FRACTION = 0.5      # из каждой недели train-части 50% файлов
TEST_B_MALWARE_SHARE = 0.05    # тестовая B: 5/95
TEST_B_VARIANTS = 10           # число случайных вариантов тестовой B
VALIDATION_ES_MALWARE_SHARE = 0.05   # окно ранней остановки 5/95
CHALLENGE_MALWARE_SHARE = 0.05       # challenge: 5% challenge + 95% легитимных
CHALLENGE_LEGIT_SEED = 50000         # seed выборки легитимных для challenge
DATA_SEED = 42                 # seed операций с данными (общий для всех моделей)
MODEL_SEEDS = [0, 1, 2]        # 3 запуска обучения каждой конфигурации

# ---------------------------------------------------------------- группы признаков
# EMBER v3: general (7), header (74), section (224), imports (1282),
# exports (129), strings (177), histogram (256), byteentropy (256),
# datadirectories (34), richheader (33), authenticode (8),
# pefilewarnings (88). Header без coff.machine и optional.subsystem (74-2)
# плюс OHE этих двух признаков (36+14=50) -> 122.
GROUP_ORDER = ["headers", "strings", "bytes", "api"]
CONFIGS = {
    "headers": ["headers"],
    "strings": ["strings"],
    "bytes": ["bytes"],
    "api": ["api"],
    "fusion": ["headers", "strings", "bytes", "api"],
    "concat": ["headers", "strings", "bytes", "api"],
}
CONCAT_CONFIGS = {"concat"}
# Отдельная базовая модель для сравнения (LightGBM из EMBER 2024).
BASELINE_NAME = "lightgbm"
ALL_MODELS = [*CONFIGS, BASELINE_NAME]

# Индексы двух признаков header в EMBER v3, которые кодируются не thrember,
# а нашим OHE. Используются только для доступа к исходному вектору.
COFF_MACHINE_IDX = 701
OPTIONAL_SUBSYSTEM_IDX = 702
OHE_MACHINE_CATEGORIES = 36
OHE_SUBSYSTEM_CATEGORIES = 14

# ---------------------------------------------------------------- модель и обучение
EMB_DIM = 64
CLS_HIDDEN = 64
DROPOUT = 0.2
LR = 1e-3
BATCH_SIZE = 512
MAX_EPOCHS = 500
PATIENCE = 10                   # PR-AUC на 41-46 не растёт 10 эпох подряд
WARMUP_RUNS = 3                 # прогревочные прогоны перед замером инференса
TORCH_THREADS = 4
DEVICE = os.environ.get("EXPERIMENT_DEVICE", "auto")  # auto / cuda / cpu

# Каждое обучение и тестирование — в отдельном процессе: иначе замеры ОП
# искажаются переиспользованием памяти аллокатором (см. exp/workers.py).
ISOLATE_RUNS = True

# ---------------------------------------------------------------- порог и статистика
FPR_MAX = 0.01                  # максимальная полнота при FPR <= 1%
BOOTSTRAP_ROUNDS = 1000
BOOTSTRAP_SEED = 7

# ---------------------------------------------------------------- LightGBM baseline
# Параметры официального LightGBM из EMBER 2024 (examples/lgbm_config.json).
# device_type=cpu — часть официальных параметров benchmark-модели;
# при необходимости можно переопределить LGBM_DEVICE=gpu.
LGBM_PARAMS = {
    "objective": "binary",
    "task": "train",
    "boosting": "gbdt",
    "num_iterations": 500,
    "learning_rate": 0.1,
    "max_depth": -1,
    "num_leaves": 64,
    "tree_learner": "serial",
    "num_threads": 0,
    "device_type": os.environ.get("LGBM_DEVICE", "cpu"),
    "seed": 0,
    "min_data_in_leaf": 100,
    "min_sum_hessian_in_leaf": 0.001,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "bagging_seed": 0,
    "feature_fraction": 0.9,
    "feature_fraction_bynode": 0.9,
    "feature_fraction_seed": 0,
    "first_metric_only": True,
    "max_delta_step": 0,
    "lambda_l1": 0,
    "lambda_l2": 1.0,
    "verbosity": 2,
    "is_unbalance": True,
    "sigmoid": 1.0,
    "boost_from_average": True,
    "metric": ["average_precision", "auc", "binary_logloss", "binary_error"],
}
# Категориальные признаки в исходном векторе EMBER v3: general.is_pe,
# general.start_bytes[0..3], header.coff.machine, header.optional.subsystem.
# Для LightGBM наше OHE не выполняется (план).
LGBM_CATEGORICAL_FEATURES = [2, 3, 4, 5, 6, COFF_MACHINE_IDX, OPTIONAL_SUBSYSTEM_IDX]
LGBM_EARLY_STOPPING_ROUNDS = 10

# ---------------------------------------------------------------- пропуски по семействам
FAMILY_TOP = 15
FAMILY_MIN_COUNT = 10
FAMILY_CONFIDENCE_MIN = 0.5
FAMILY_UNSPECIFIED = "семейство не указано"

# ---------------------------------------------------------------- SHAP
SHAP_BACKGROUND = 200           # объекты фона DeepExplainer (из train)
SHAP_MAX_PER_CATEGORY = 200     # до 200 TP / TN / FP / FN
SHAP_TOP_N = 10                 # топ-10 признаков для TP и FP
SHAP_MODEL_SEED = 0             # какая из 3 моделей объясняется
SHAP_CHUNK = 25                 # объектов за один вызов DeepExplainer

# ---------------------------------------------------------------- предобработка
PREP_CHUNK_SIZE = 20_000        # строк за один проход при масштабировании
