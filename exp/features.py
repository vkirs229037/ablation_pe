"""Признаки EMBER 2024 (feature version 3): разбиение на 4 группы и предобработка.

Векторизация EMBER выполняется пакетом thrember. Наш код:
  * читает готовый вектор X_<subset>.dat (2568 признаков EMBER v3);
  * убирает coff.machine и optional.subsystem и вместо них добавляет OHE
    (36 + 14 = 50 столбцов), как требует план;
  * переставляет блоки EMBER в 4 группы: headers, strings, bytes, api;
  * применяет log1p (для знаковых — sign(x)·log1p(|x|)) к счётчикам,
    размерам и меткам времени;
  * обучает StandardScaler только на train.

Итоговая размерность: 2616 = (74-2+50 + 224 + 34 + 33 + 7 + 8 + 88)
+ 177 + (256+256) + (1282+129).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C

# ---------------------------------------------------------------- названия категорий
# Списки взяты из HeaderFileInfo пакета thrember (EMBER feature version 3).
MACHINE_TYPES = [
    "UNKNOWN", "I386", "R3000", "R4000", "R10000", "WCEMIPSV2", "ALPHA", "SH3",
    "SH3DSP", "SH3E", "SH4", "SH5", "ARM", "THUMB", "ARMNT", "AM33", "POWERPC",
    "POWERPCFP", "IA64", "MIPS16", "ALPHA64", "AXP64", "MIPSFPU", "MIPSFPU16",
    "TRICORE", "CEF", "EBC", "RISCV32", "RISCV64", "RISCV128", "LOONGARCH32",
    "LOONGARCH64", "AMD64", "M32R", "ARM64", "CEE",
]
SUBSYSTEM_TYPES = [
    "UNKNOWN", "NATIVE", "WINDOWS_GUI", "WINDOWS_CUI", "OS2_CUI", "POSIX_CUI",
    "NATIVE_WINDOWS", "WINDOWS_CE_GUI", "EFI_APPLICATION",
    "EFI_BOOT_SERVICE_DRIVER", "EFI_RUNTIME_DRIVER", "EFI_ROM", "XBOX",
    "WINDOWS_BOOT_APPLICATION",
]
assert len(MACHINE_TYPES) == C.OHE_MACHINE_CATEGORIES
assert len(SUBSYSTEM_TYPES) == C.OHE_SUBSYSTEM_CATEGORIES

# Порядок StringExtractor.regex_idxs в thrember — sorted(self._regexes).
STRING_PATTERN_NAMES = [
    ".click(", "/EmbeddedFile", "/FlateDecode", "/URI", "/bin/", "/dev/", "/proc/",
    "/tmp/", "/usr/", "<script", "Invoke-Command", "Invoke-Expression",
    "Start-process", "base64", "base64string", "btc_wallet", "cache", "certificate",
    "clipboard", "command", "connect", "cookie", "create", "crypt", "debug", "decode",
    "delete", "desktop", "directory", "disk", "dos_msg", "download", "email_addr",
    "encode", "enum", "environment", "exit", "file", "file_path", "ftp", "get",
    "hidden", "hostname", "html", "http", "http://", "https://", "install", "internet",
    "ipv4_addr", "ipv6_addr", "javascript", "keyboard", "mac_addr", "memory", "module",
    "mutex", "onlick", "password", "post", "powershell", "privilege", "process",
    "registry_key", "remote", "resource", "security", "service", "shell", "snapshot",
    "system", "thread", "token", "url", "useragent", "wallet", "window",
]
assert len(STRING_PATTERN_NAMES) == 77

IMAGE_CHARACTERISTICS = [
    "RELOCS_STRIPPED", "EXECUTABLE_IMAGE", "LINE_NUMS_STRIPPED", "LOCAL_SYMS_STRIPPED",
    "AGGRESIVE_WS_TRIM", "LARGE_ADDRESS_AWARE", "16BIT_MACHINE", "BYTES_REVERSED_LO",
    "32BIT_MACHINE", "DEBUG_STRIPPED", "REMOVABLE_RUN_FROM_SWAP", "NET_RUN_FROM_SWAP",
    "SYSTEM", "DLL", "UP_SYSTEM_ONLY", "BYTES_REVERSED_HI",
]
DLL_CHARACTERISTICS = [
    "HIGH_ENTROPY_VA", "DYNAMIC_BASE", "FORCE_INTEGRITY", "NX_COMPAT", "NO_ISOLATION",
    "NO_SEH", "NO_BIND", "APPCONTAINER", "WDM_DRIVER", "GUARD_CF",
    "TERMINAL_SERVER_AWARE",
]
DOS_MEMBERS = [
    "e_magic", "e_cblp", "e_cp", "e_crlc", "e_cparhdr", "e_minalloc", "e_maxalloc",
    "e_ss", "e_sp", "e_csum", "e_ip", "e_cs", "e_lfarlc", "e_ovno", "e_oemid",
    "e_oeminfo", "e_lfanew",
]
DATA_DIRECTORY_NAMES = [
    "EXPORT", "IMPORT", "RESOURCE", "EXCEPTION", "SECURITY", "BASERELOC", "DEBUG",
    "COPYRIGHT", "GLOBALPTR", "TLS", "LOAD_CONFIG", "BOUND_IMPORT", "IAT",
    "DELAY_IMPORT", "COM_DESCRIPTOR", "RESERVED",
]


def _header_names() -> list[str]:
    """Имена 74 признаков HeaderFileInfo в порядке thrember."""
    names = [
        "header.coff.timestamp", "header.coff.number_of_sections",
        "header.coff.number_of_symbols", "header.coff.sizeof_optional_header",
        "header.coff.pointer_to_symbol_table", "header.coff.machine",
        "header.optional.subsystem", "header.optional.major_image_version",
        "header.optional.minor_image_version", "header.optional.major_linker_version",
        "header.optional.minor_linker_version",
        "header.optional.major_operating_system_version",
        "header.optional.minor_operating_system_version",
        "header.optional.major_subsystem_version", "header.optional.minor_subsystem_version",
        "header.optional.sizeof_code", "header.optional.sizeof_headers",
        "header.optional.sizeof_image", "header.optional.sizeof_initialized_data",
        "header.optional.sizeof_uninitialized_data", "header.optional.sizeof_stack_reserve",
        "header.optional.sizeof_stack_commit", "header.optional.sizeof_heap_reserve",
        "header.optional.sizeof_heap_commit", "header.optional.address_of_entrypoint",
        "header.optional.base_of_code", "header.optional.image_base",
        "header.optional.section_alignment", "header.optional.checksum",
        "header.optional.number_of_rvas_and_sizes",
    ]
    names += [f"header.coff.characteristics.{x}" for x in IMAGE_CHARACTERISTICS]
    names += [f"header.optional.dll_characteristics.{x}" for x in DLL_CHARACTERISTICS]
    names += [f"header.dos.{x}" for x in DOS_MEMBERS]
    assert len(names) == 74
    return names


def _original_names() -> list[str]:
    """Имена всех 2568 столбцов исходного вектора EMBER v3."""
    names: list[str] = []
    names += ["general.size", "general.entropy", "general.is_pe"]
    names += [f"general.start_byte_{i}" for i in range(4)]
    names += [f"histogram.{i}" for i in range(256)]
    names += [f"byteentropy.{i}" for i in range(256)]
    names += ["strings.numstrings", "strings.avlength", "strings.printables"]
    names += [f"strings.printabledist.{i}" for i in range(96)]
    names += ["strings.entropy"]
    names += [f"strings.{x}" for x in STRING_PATTERN_NAMES]
    names += _header_names()
    names += [
        "section.n_sections", "section.n_zero_size", "section.n_empty_name",
        "section.n_rx", "section.n_w", "section.max_entropy", "section.min_entropy",
        "section.max_size_ratio", "section.min_size_ratio", "section.max_vsize_ratio",
        "section.min_vsize_ratio",
    ]
    for block in ("section_sizes", "section_vsize", "section_entropy",
                  "section_characteristics"):
        names += [f"section.{block}_hash.{i}" for i in range(50)]
    names += [f"section.entry_name_hash.{i}" for i in range(10)]
    names += ["section.overlay_size", "section.overlay_size_ratio", "section.overlay_entropy"]
    names += ["imports.length_imports", "imports.length_libraries"]
    names += [f"imports.libraries_hash.{i}" for i in range(256)]
    names += [f"imports.functions_hash.{i}" for i in range(1024)]
    names += ["exports.length"]
    names += [f"exports.hash.{i}" for i in range(128)]
    for d in DATA_DIRECTORY_NAMES:
        names += [f"datadirectories.{d}.size", f"datadirectories.{d}.virtual_address"]
    names += ["datadirectories.has_relocs", "datadirectories.has_dynamic_relocs"]
    names += ["richheader.number_of_pairs"]
    names += [f"richheader.hash.{i}" for i in range(32)]
    names += [
        "authenticode.num_certs", "authenticode.self_signed",
        "authenticode.empty_program_name", "authenticode.no_countersigner",
        "authenticode.parse_error", "authenticode.chain_max_depth",
        "authenticode.latest_signing_time", "authenticode.signing_time_diff",
    ]
    names += [f"pefilewarnings.flag.{i}" for i in range(87)]
    names += ["pefilewarnings.count"]
    assert len(names) == C.EXPECTED_DIM, len(names)
    return names


@dataclass
class FeatureLayout:
    """Соответствие между исходным вектором EMBER v3 и итоговой матрицей."""
    original_dim: int
    dim: int
    keep_idx: np.ndarray          # исходные индексы в итоговом порядке без OHE
    ohe_position: int             # позиция вставки OHE (конец блока headers)
    group_slices: dict[str, tuple[int, int]]
    feature_names: list[str]
    log_mask_parts: np.ndarray    # длина len(keep_idx), какие столбцы log1p
    machine_categories: list[str]
    subsystem_categories: list[str]


def _sign_log1p(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


def _log_mask_original() -> np.ndarray:
    """Какие столбцы EMBER v3 являются счётчиками/размерами/метками времени.

    Не масштабируются log1p: нормированные гистограммы (histogram,
    byteentropy, printabledist), бинарные флаги, версии, отношения и энтропии.
    Для хешированных признаков (могут быть отрицательными из-за alternate_sign)
    применяется sign(x)·log1p(|x|).
    """
    m = np.zeros(C.EXPECTED_DIM, dtype=bool)
    # general
    m[0] = True                                          # size
    # histogram (7:263) и byteentropy (263:519) — нормированные распределения
    # strings: numstrings, avlength, printables, string_counts; printabledist и entropy — нет
    m[[519, 520, 521]] = True
    m[619:696] = True
    # header: timestamp, counts, sizes, pointers, addresses, DOS-поля; версии и флаги — нет
    m[[696, 697, 698, 699, 700]] = True
    m[711:726] = True                                    # sizes, addresses, checksum, rvas
    m[726:753] = False                                   # флаги image/dll characteristics
    m[753:770] = True                                    # DOS header
    # section: счётчики general, хеши размеров/энтропии/флагов/имени, overlay size
    m[770:775] = True
    m[781:992] = True                                    # sizes/vsize/entropy/char/entry + overlay.size
    # imports: длины, хеши библиотек и функций
    m[994:2276] = True
    # exports: длина и хеш
    m[2276:2405] = True
    # datadirectories: размеры и виртуальные адреса; has_relocs/has_dynamic_relocs — флаги
    m[2405:2437] = True
    # richheader: число пар и хеши
    m[2439:2472] = True
    # authenticode: num_certs, chain_max_depth, latest_signing_time, signing_time_diff
    m[[2472, 2477, 2478, 2479]] = True
    # pefilewarnings: 87 флагов + count
    m[2567] = True
    return m


def build_layout() -> FeatureLayout:
    machine_idx = C.COFF_MACHINE_IDX
    subsystem_idx = C.OPTIONAL_SUBSYSTEM_IDX
    names = _original_names()
    log_orig = _log_mask_original()

    # Группа 1 (headers): general, header (без двух категорий), section,
    # datadirectories, richheader, authenticode, pefilewarnings.
    headers = (
        list(range(0, 7))
        + [i for i in range(696, 770) if i not in (machine_idx, subsystem_idx)]
        + list(range(770, 994))
        + list(range(2405, 2439))
        + list(range(2439, 2472))
        + list(range(2472, 2480))
        + list(range(2480, 2568))
    )
    assert len(headers) == 466
    strings = list(range(519, 696))
    bytes_ = list(range(7, 519))                 # histogram + byteentropy
    api = list(range(994, 2405))                # imports + exports
    keep_idx = np.asarray(headers + strings + bytes_ + api, dtype=np.int64)
    assert len(keep_idx) == 2566

    ohe_names = [f"header.coff.machine={x}" for x in MACHINE_TYPES]
    ohe_names += [f"header.optional.subsystem={x}" for x in SUBSYSTEM_TYPES]
    assert len(ohe_names) == 50

    # OHE вставляется в конец группы headers.
    ohe_position = len(headers)
    feature_names = [names[i] for i in keep_idx[:ohe_position]] + ohe_names + [
        names[i] for i in keep_idx[ohe_position:]
    ]
    assert len(feature_names) == 2616

    group_slices = {
        "headers": (0, ohe_position + 50),
        "strings": (ohe_position + 50, ohe_position + 50 + 177),
        "bytes": (ohe_position + 50 + 177, ohe_position + 50 + 177 + 512),
        "api": (ohe_position + 50 + 177 + 512, ohe_position + 50 + 177 + 512 + 1411),
    }
    assert group_slices["api"][1] == 2616
    assert group_slices["headers"][1] - group_slices["headers"][0] == 516

    return FeatureLayout(
        original_dim=C.EXPECTED_DIM,
        dim=2616,
        keep_idx=keep_idx,
        ohe_position=ohe_position,
        group_slices=group_slices,
        feature_names=feature_names,
        log_mask_parts=log_orig[keep_idx],
        machine_categories=MACHINE_TYPES,
        subsystem_categories=SUBSYSTEM_TYPES,
    )


class Preprocessor:
    """OHE двух категориальных признаков + log1p + StandardScaler (fit на train)."""

    def __init__(self, layout: FeatureLayout):
        self.layout = layout
        self.ohe = OneHotEncoder(
            categories=[np.arange(C.OHE_MACHINE_CATEGORIES), np.arange(C.OHE_SUBSYSTEM_CATEGORIES)],
            handle_unknown="ignore", sparse_output=False, dtype=np.float32,
        )
        self.scaler = StandardScaler()

    def _codes(self, X_src, rows: np.ndarray) -> np.ndarray:
        machine = np.asarray(X_src[rows, C.COFF_MACHINE_IDX], dtype=np.int32)
        subsystem = np.asarray(X_src[rows, C.OPTIONAL_SUBSYSTEM_IDX], dtype=np.int32)
        return np.column_stack([machine, subsystem])

    def encode_chunk(self, X_src, rows: np.ndarray) -> np.ndarray:
        """log1p + OHE для одного chunk; возвращает (n, 2616) float32."""
        raw = np.asarray(X_src[rows], dtype=np.float32)
        parts = raw[:, self.layout.keep_idx]            # копия нужных столбцов
        m = self.layout.log_mask_parts
        x = parts[:, m]
        parts[:, m] = _sign_log1p(x)
        ohe = self.ohe.transform(self._codes(X_src, rows))
        pos = self.layout.ohe_position
        out = np.empty((len(rows), self.layout.dim), dtype=np.float32)
        out[:, :pos] = parts[:, :pos]
        out[:, pos:pos + ohe.shape[1]] = ohe
        out[:, pos + ohe.shape[1]:] = parts[:, pos:]
        return out

    def fit(self, X_src, rows: np.ndarray, chunk_size: int = C.PREP_CHUNK_SIZE) -> "Preprocessor":
        """Обучить OHE и StandardScaler только на строках train."""
        self.ohe.fit(self._codes(X_src, rows))
        for i in range(0, len(rows), chunk_size):
            self.scaler.partial_fit(self.encode_chunk(X_src, rows[i:i + chunk_size]))
        assert self.scaler.n_features_in_ == self.layout.dim
        return self

    def transform_to_memmap(self, specs, path, chunk_size: int = C.PREP_CHUNK_SIZE) -> int:
        """Записать стандартизованные признаки в .npy.

        specs — список пар (X_src, rows), строки идут в порядке specs.
        """
        n = sum(len(rows) for _, rows in specs)
        mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                       shape=(n, self.layout.dim))
        offset = 0
        for X_src, rows in specs:
            for i in range(0, len(rows), chunk_size):
                x = self.scaler.transform(self.encode_chunk(X_src, rows[i:i + chunk_size]))
                mm[offset:offset + len(x)] = x
                offset += len(x)
        mm.flush()
        del mm
        assert offset == n
        return n
