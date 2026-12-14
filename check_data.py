"""Проверка комплектности данных EMBER 2024 перед запуском эксперимента.

Проверяет:
  * наличие сырых *.jsonl для train / test / challenge;
  * 52 недели train и 12 недель test;
  * наличие Win32, Win64 и Dot_Net в каждой неделе;
  * наличие X_train.dat / X_test.dat / X_challenge.dat;
  * совпадение числа строк JSONL и строк в соответствующем X-файле;
  * обязательные метаданные в первой строке каждого файла;
  * число PE-строк в challenge (в EMBER 2024 их 4844).

Запуск:
    EMBER2024_DIR=/path/to/ember2024 python check_data.py
    python check_data.py --data-dir /path/to/ember2024
"""
import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

from exp import config as C
from exp.data import jsonl_paths, vector_rows, week_start

log = logging.getLogger("check")
PE_FILE_TAGS = {"Win32": ("Win32",), "Win64": ("Win64",), ".NET": ("Dot_Net", ".NET")}


def _pe_file_tag(name: str):
    for tag, aliases in PE_FILE_TAGS.items():
        if any(a in name for a in aliases):
            return tag
    return None


def check(data_dir: Path | None = None) -> bool:
    if data_dir is not None:
        C.DATA_DIR = Path(data_dir).expanduser()
        C.VECTOR_FILE = {s: C.DATA_DIR / f"X_{s}.dat" for s in ("train", "test", "challenge")}

    if not C.DATA_DIR.exists():
        log.error("Нет каталога данных: %s", C.DATA_DIR)
        return False

    log.info("Проверка данных в %s", C.DATA_DIR)
    ok = True
    expected_weeks = {"train": C.EXPECTED_TRAIN_WEEKS, "test": C.EXPECTED_TEST_WEEKS}

    for subset in ("train", "test", "challenge"):
        try:
            paths = jsonl_paths(subset)
        except FileNotFoundError as e:
            log.error("%s", e)
            ok = False
            continue
        log.info("%s: JSONL-файлов %d", subset, len(paths))

        if subset in expected_weeks:
            weeks = sorted({week_start(p) for p in paths})
            if len(weeks) != expected_weeks[subset]:
                log.error("%s: недель %d, ожидалось %d", subset, len(weeks),
                          expected_weeks[subset])
                ok = False
            week_tags = defaultdict(set)
            extra = 0
            for p in paths:
                tag = _pe_file_tag(p.name)
                week_tags[week_start(p)].add(tag)
                if tag is None:
                    extra += 1
            for w, tags in sorted(week_tags.items()):
                missing = [t for t in PE_FILE_TAGS if t not in tags]
                if missing:
                    log.error("%s, неделя %s: нет PE-файлов типов %s",
                              subset, w, missing)
                    ok = False
            if extra:
                log.warning("%s: %d JSONL-файлов не PE-типа; они будут отфильтрованы",
                            subset, extra)

        if subset == "challenge":
            n_pe = 0
            for p in paths:
                with p.open(encoding="utf-8") as f:
                    for line in f:
                        obj = json.loads(line)
                        ft = obj.get(C.FILE_TYPE_FIELD)
                        if isinstance(ft, str):
                            ft = ft.strip()
                        if ft in C.PE_TYPES:
                            n_pe += 1
            log.info("challenge: PE-строк %d", n_pe)
            if n_pe != 4844:
                log.warning("challenge: PE-строк %d, в EMBER 2024 PE-challenge 4844",
                            n_pe)

        need = {C.SHA256_FIELD, C.LABEL_FIELD, C.FILE_TYPE_FIELD}
        if subset == "challenge":
            need |= {C.FAMILY_FIELD, C.FAMILY_CONFIDENCE_FIELD}
        for p in paths:
            with p.open(encoding="utf-8") as f:
                line = f.readline()
            if not line:
                log.error("%s: пустой файл %s", subset, p.name)
                ok = False
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                log.error("%s: не JSON в %s: %s", subset, p.name, e)
                ok = False
                continue
            missing = need - set(obj)
            if missing:
                log.error("%s: в файле %s нет ключей %s", subset, p.name, sorted(missing))
                ok = False

        x_path = C.VECTOR_FILE[subset]
        if not x_path.exists():
            log.error("%s: нет %s — нужен этап vectorize", subset, x_path)
            ok = False
        else:
            try:
                n_x = vector_rows(x_path)
            except Exception as e:  # noqa: BLE001
                log.error("%s: %s", subset, e)
                ok = False
            else:
                n_lines = 0
                for p in paths:
                    with p.open("rb") as f:
                        n_lines += sum(1 for _ in f)
                log.info("%s: строк в JSONL %d, строк в %s %d",
                         subset, n_lines, x_path.name, n_x)
                if n_lines != n_x:
                    log.error("%s: число строк JSONL (%d) и X (%d) не совпадает",
                              subset, n_lines, n_x)
                    ok = False

        y_path = C.DATA_DIR / f"y_{subset}.dat"
        if not y_path.exists():
            log.warning("%s: нет %s (метки читаются из JSONL, но thrember обычно "
                        "создаёт и y-файл)", subset, y_path.name)

    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="каталог EMBER 2024 (по умолчанию EMBER2024_DIR / data/ember2024)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
    if not check(args.data_dir):
        log.error("Проверка данных не пройдена")
        raise SystemExit(1)
    log.info("Проверка данных пройдена")


if __name__ == "__main__":
    main()
