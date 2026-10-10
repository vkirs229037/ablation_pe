"""Показывает, в каком виде в CSV записаны сложные признаки (списки, словари, секции)."""
import pandas as pd

COLS = ["coff.characteristics", "entry", "sections", "datadirectories", "imports", "exports",
        "histogram", "byteentropy", "printabledist", "paths", "urls", "registry"]

df = pd.read_csv("data/train_features.csv", nrows=50, low_memory=False)
print("Всего столбцов:", len(df.columns))
print("Столбцы:", list(df.columns), "\n")
for c in COLS:
    if c not in df.columns:
        print(f"=== {c}: НЕТ СТОЛБЦА\n")
        continue
    vals = df[c].dropna()
    print(f"=== {c}  (dtype {df[c].dtype}, непустых в первых 50 строках: {len(vals)})")
    for v in vals.head(2):
        print(repr(str(v)[:700]))
    print()
