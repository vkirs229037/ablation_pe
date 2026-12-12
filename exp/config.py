"""Параметры эксперимента. Все значения взяты из плана эксперимента."""
from pathlib import Path

# ---------------------------------------------------------------- пути
DATA_DIR = Path("data")
TRAIN_CSV = DATA_DIR / "train_features.csv"
# Если файла с test-частью EMBER нет (Tabular EMBER с Kaggle содержит только train),
# test-часть выделяется из train_features.csv по времени появления файла (столбец
# APPEARED_COL): файлы, появившиеся начиная с месяца-границы, идут в test.
# Граница = TEMPORAL_TEST_FROM, а если он None — выбирается автоматически так, чтобы
# в test попала доля TEMPORAL_TEST_FRACTION размеченных объектов (последние месяцы).
# Если нет и столбца даты — случайное стратифицированное разбиение (предупреждение в логе).
TEST_CSV = DATA_DIR / "test_features.csv"
OUT_DIR = Path("results")

LABEL_COL = "label"
AVCLASS_COL = "avclass"       # семейство ВПО по AVClass (для разбора пропусков)
APPEARED_COL = "appeared"
TEMPORAL_TEST_FROM: str | None = None   # например "2018-09"; None — автоматически
TEMPORAL_TEST_FRACTION = 0.20
FALLBACK_TEST_FRACTION = 0.25

# Если автоматический поиск столбца по имени из плана не сработал
# (например, столбец называется "strings.entropy", а таких несколько),
# укажите соответствие здесь: {"имя из плана": "имя столбца в CSV"}.
COLUMN_ALIASES: dict[str, str] = {}

# ---------------------------------------------------------------- выборки
SAMPLE_FRACTION = 0.20        # стратифицированная подвыборка 20% из каждой части
VAL_FRACTION = 0.15           # доля train-части под валидацию
VAL_MALWARE_SHARE = 0.05      # баланс валидации 5/95
TEST_B_MALWARE_SHARE = 0.05   # баланс тестовой B 5/95
TEST_B_VARIANTS = 10          # число случайных вариантов тестовой B
DATA_SEED = 42                # seed всех операций с данными (одинаков для всех моделей)
MODEL_SEEDS = [0, 1, 2]       # 3 запуска обучения каждой конфигурации
CSV_CHUNKSIZE = 20_000

# ---------------------------------------------------------------- группы признаков
GROUP_ORDER = ["headers", "strings", "bytes", "api"]

HEADER_NUMERIC = [
    "size", "vsize", "has_debug", "exports_counts", "imports_counts",
    "has_relocations", "has_resources", "has_signature", "has_tls", "symbols",
    "coff.timestamp",
    "optional.major_image_version", "optional.minor_image_version",
    "optional.major_linker_version", "optional.minor_linker_version",
    "optional.major_operating_system_version", "optional.minor_operating_system_version",
    "optional.major_subsystem_version", "optional.minor_subsystem_version",
    "optional.sizeof_code", "optional.sizeof_headers", "optional.sizeof_heap_commit",
]
HEADER_LOG = {
    "size", "vsize", "exports_counts", "imports_counts", "symbols",
    "optional.sizeof_code", "optional.sizeof_headers", "optional.sizeof_heap_commit",
}
HEADER_CATEGORICAL = ["entry", "coff.machine", "optional.subsystem", "optional.magic"]
# наборы флагов: MultiLabelBinarizer, отдельный на каждый признак
HEADER_FLAGS = ["coff.characteristics", "optional.dll_characteristics"]
HEADER_SECTIONS = "sections"
HEADER_DATADIRS = "datadirectories"

STRINGS_NUMERIC = ["numstrings", "avlength", "printables", "entropy", "paths", "urls", "registry", "MZ"]
STRINGS_LOG = {"numstrings", "printables", "paths", "urls", "registry", "MZ"}
STRINGS_DIST = "printabledist"

BYTES_LISTS = ["histogram", "byteentropy"]
# ожидаемая длина числовых списков EMBER; при несовпадении этап prepare останавливается
LIST_LENGTHS = {"histogram": 256, "byteentropy": 256, "printabledist": 96}

API_IMPORTS = "imports"
API_EXPORTS = "exports"

# ---------------------------------------------------------------- кодирование
# В 'entry' (имя секции точки входа) тысячи редких значений. Значения, встреченные
# в обучающей выборке реже OHE_MIN_FREQUENCY раз, и новые значения в тесте
# попадают в один общий столбец «редкое значение».
OHE_MIN_FREQUENCY = 10
HASH_IMPORTS = 2 ** 12        # 4096
HASH_EXPORTS = 2 ** 10        # 1024
TOP_SECTIONS = 20
# histogram, byteentropy, printabledist — распределения; нормируются на сумму
# по строке (как в оригинальной EMBER), чтобы группа не зависела от размера файла.
NORMALIZE_DISTRIBUTIONS = True

# ---------------------------------------------------------------- модель и обучение
EMB_DIM = 64
CLS_HIDDEN = 64
DROPOUT = 0.2
LR = 1e-3
BATCH_SIZE = 512
MAX_EPOCHS = 30
PATIENCE = 5
TORCH_THREADS = 4             # фиксируется явно; укажите в работе
# Каждое обучение и тестирование — в отдельном процессе: иначе замеры ОП искажает
# переиспользование памяти аллокатором (см. exp/workers.py)
ISOLATE_RUNS = True

CONFIGS = {
    "headers": ["headers"],
    "strings": ["strings"],
    "bytes": ["bytes"],
    "api": ["api"],
    "fusion": ["headers", "strings", "bytes", "api"],
    "concat": ["headers", "strings", "bytes", "api"],
}
# Базовая модель для сравнения с fusion — «обычный» MLP без разделения признаков на группы
# (как DNN у Kim et al., 2019): все признаки подаются одним вектором в одну подсеть.
# Ширина её выхода = EMB_DIM × число групп (4 × 64 = 256), как у конкатенации эмбеддингов
# fusion, и классификатор тот же; отличие от fusion только в том, что первый слой полносвязный
# (каждый нейрон видит все группы), а не блочно-диагональный (подсеть видит только свою группу).
CONCAT_CONFIGS = {"concat"}

# ---------------------------------------------------------------- порог и тест
FPR_MAX = 0.01                # порог: max recall при FPR < 1%
WARMUP_RUNS = 3
BOOTSTRAP_ROUNDS = 1000

# ---------------------------------------------------------------- пропуски по семействам AVClass
FAMILY_TOP = 15               # сколько самых частых семейств показывать отдельно
FAMILY_MIN_COUNT = 10         # семейство показывается отдельно, если в тестовом пуле ≥ стольких ВПО

# ---------------------------------------------------------------- SHAP
SHAP_BACKGROUND = 200         # объектов фона (по 100 каждого класса)
SHAP_TP_TN = 100
SHAP_FP_FN_MAX = 200
SHAP_MODEL_SEED = 0           # какая из 3 моделей объясняется
SHAP_TEST_B_VARIANT = 0       # на каком варианте тестовой B
SHAP_CHUNK = 50               # объектов за один вызов DeepExplainer
TOP_N = 20
WATERFALL_PER_TYPE = 2        # waterfall-графиков на FP и на FN для каждой конфигурации
