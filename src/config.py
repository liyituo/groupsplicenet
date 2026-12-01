"""项目级配置、特征注册表与开集协议定义。

本模块只保存“静态约定”和可序列化配置，不包含任何依赖数据集的统计量。
所有随数据变化的内容（分位数、均值、方差、阈值）都必须在训练集或已知验证集上
单独拟合，绝不能写死在配置中。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# ---------------------------------------------------------------------------
# 开集协议
# ---------------------------------------------------------------------------

DEFAULT_KNOWN_CLASSES: tuple[str, ...] = (
    "BENIGN",
    "DoS Hulk",
    "DDoS",
    "PortScan",
    "FTP-Patator",
    "SSH-Patator",
    "DoS GoldenEye",
    "DoS Slowhttptest",
)

DEFAULT_UNKNOWN_CLASSES: tuple[str, ...] = (
    "Bot",
    "Web Attack-Brute Force",
    "Web Attack-XSS",
    "Infiltration",
)

# CIC-IDS2017 MachineLearningCSV 中已知的攻击/良性类别。这里用于显式审计
# “存在但未加入当前协议”的类别，绝不允许把它们静默并入 BENIGN。
ALL_CICIDS2017_LABELS: tuple[str, ...] = (
    "BENIGN",
    "DoS Hulk",
    "DDoS",
    "PortScan",
    "FTP-Patator",
    "SSH-Patator",
    "DoS GoldenEye",
    "DoS Slowhttptest",
    "Bot",
    "Web Attack-Brute Force",
    "Web Attack-XSS",
    "Web Attack-Sql Injection",
    "Infiltration",
    "Heartbleed",
    "DoS slowloris",
)

# CSE-CIC-IDS2018 的规范类别名（官方 CSV 原样拼写，含官方拼写错误 Infilteration）。
CICIDS2018_LABELS: tuple[str, ...] = (
    "Benign",
    "Bot",
    "DDOS attack-HOIC",
    "DDOS attack-LOIC-UDP",
    "DDoS attacks-LOIC-HTTP",
    "DoS attacks-GoldenEye",
    "DoS attacks-Hulk",
    "DoS attacks-SlowHTTPTest",
    "DoS attacks-Slowloris",
    "FTP-BruteForce",
    "SSH-Bruteforce",
    "Infilteration",
    "Brute Force -Web",
    "Brute Force -XSS",
    "SQL Injection",
)

DATASET_LABELS: dict[str, tuple[str, ...]] = {
    "CICIDS2017": ALL_CICIDS2017_LABELS,
    "CICIDS2018": CICIDS2018_LABELS,
}

# 2018 默认开集协议：8 个已知类 + 4 个未知攻击家族。
# 注意 2018 没有 PortScan，DDoS 拆成多个变体，因此不能原样复用 2017 的类别表。
CICIDS2018_KNOWN_CLASSES: tuple[str, ...] = (
    "Benign",
    "DoS attacks-Hulk",
    "DoS attacks-GoldenEye",
    "DoS attacks-SlowHTTPTest",
    "DDoS attacks-LOIC-HTTP",
    "DDOS attack-HOIC",
    "FTP-BruteForce",
    "SSH-Bruteforce",
)

CICIDS2018_UNKNOWN_CLASSES: tuple[str, ...] = (
    "Bot",
    "Infilteration",
    "Brute Force -Web",
    "Brute Force -XSS",
)

CICIDS2018_PROTOCOL_B_ROTATIONS: dict[int, tuple[str, ...]] = {
    0: CICIDS2018_UNKNOWN_CLASSES,
    1: ("Bot", "SQL Injection", "DoS attacks-Slowloris", "Brute Force -Web"),
    2: ("Infilteration", "Brute Force -XSS", "SQL Injection", "DoS attacks-Slowloris"),
    3: ("Bot", "Brute Force -XSS", "DoS attacks-Slowloris", "DDOS attack-LOIC-UDP"),
}

# Protocol B 固定已知类池，只轮换被保留的未知攻击家族，使跨协议比较可以在
# “已知类别数量/映射”保持稳定的条件下进行。其他未选攻击类会被显式排除。
PROTOCOL_B_UNKNOWN_ROTATIONS: dict[int, tuple[str, ...]] = {
    0: DEFAULT_UNKNOWN_CLASSES,
    1: ("Bot", "Heartbleed", "DoS slowloris", "Web Attack-Sql Injection"),
    2: (
        "Web Attack-Brute Force",
        "Web Attack-XSS",
        "Infiltration",
        "Heartbleed",
    ),
    3: ("Bot", "Web Attack-Sql Injection", "DoS slowloris", "Infiltration"),
}

PROTOCOL_DEFINITIONS: dict[str, dict[str, Any]] = {
    "A": {
        "description": "主协议：8 个已知类别，4 个默认未知攻击家族。",
        "known": DEFAULT_KNOWN_CLASSES,
        "unknown": DEFAULT_UNKNOWN_CLASSES,
    },
    "B": {
        "description": (
            "Unknown Family Rotation：固定默认 8 个已知类别，通过 rotation "
            "或 --unknown-classes 改变保留的未知攻击家族。"
        ),
        "known": DEFAULT_KNOWN_CLASSES,
        "unknown_by_rotation": PROTOCOL_B_UNKNOWN_ROTATIONS,
    },
    "C": {
        "description": (
            "Split Sensitivity：类别与 Protocol A 一致，显式比较 group-aware、"
            "random stratified reference 和（若时间元数据允许）temporal split。"
        ),
        "known": DEFAULT_KNOWN_CLASSES,
        "unknown": DEFAULT_UNKNOWN_CLASSES,
    },
}

DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)

# CSE-CIC-IDS2018 协议定义。2018 无 PortScan，DDoS 拆为多个变体，
# 因此独立定义而不是复用 2017 的类别表。
PROTOCOL_DEFINITIONS_2018: dict[str, dict[str, Any]] = {
    "A": {
        "description": "2018 主协议：8 个已知类别，4 个默认未知攻击家族。",
        "known": CICIDS2018_KNOWN_CLASSES,
        "unknown": CICIDS2018_UNKNOWN_CLASSES,
    },
    "B": {
        "description": (
            "2018 Unknown Family Rotation：固定 8 个已知类别，"
            "通过 rotation 或 --unknown-classes 改变保留的未知家族。"
        ),
        "known": CICIDS2018_KNOWN_CLASSES,
        "unknown_by_rotation": CICIDS2018_PROTOCOL_B_ROTATIONS,
    },
    "C": {
        "description": (
            "2018 Split Sensitivity：类别同 Protocol A，比较 group-aware、"
            "random stratified reference 与 temporal split。"
        ),
        "known": CICIDS2018_KNOWN_CLASSES,
        "unknown": CICIDS2018_UNKNOWN_CLASSES,
    },
}

PROTOCOL_DEFINITIONS_BY_DATASET: dict[str, dict[str, dict[str, Any]]] = {
    "CICIDS2017": PROTOCOL_DEFINITIONS,
    "CICIDS2018": PROTOCOL_DEFINITIONS_2018,
}

# ---------------------------------------------------------------------------
# 六组协议语义特征注册表
# ---------------------------------------------------------------------------
# 使用列名称映射而不是列索引。每个规范字段只能出现在一个组内。
GROUP_ORDER: tuple[str, ...] = (
    "duration_volume",
    "packet_length",
    "iat",
    "direction",
    "tcp_flags_window",
    "active_idle",
)

GROUP_DISPLAY_NAMES: dict[str, str] = {
    "duration_volume": "Duration & Volume",
    "packet_length": "Packet Length",
    "iat": "Inter-Arrival Time",
    "direction": "Directionality",
    "tcp_flags_window": "TCP Flags & Window",
    "active_idle": "Active / Idle",
}

GROUP_FEATURES: dict[str, tuple[str, ...]] = {
    "duration_volume": (
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Total Length of Fwd Packets",
        "Total Length of Bwd Packets",
        "Flow Bytes/s",
        "Flow Packets/s",
        "Subflow Fwd Packets",
        "Subflow Fwd Bytes",
        "Subflow Bwd Packets",
        "Subflow Bwd Bytes",
    ),
    "packet_length": (
        "Fwd Packet Length Max",
        "Fwd Packet Length Min",
        "Fwd Packet Length Mean",
        "Fwd Packet Length Std",
        "Bwd Packet Length Max",
        "Bwd Packet Length Min",
        "Bwd Packet Length Mean",
        "Bwd Packet Length Std",
        "Min Packet Length",
        "Max Packet Length",
        "Packet Length Mean",
        "Packet Length Std",
        "Packet Length Variance",
        "Average Packet Size",
        "Avg Fwd Segment Size",
        "Avg Bwd Segment Size",
    ),
    "iat": (
        "Flow IAT Mean",
        "Flow IAT Std",
        "Flow IAT Max",
        "Flow IAT Min",
        "Fwd IAT Total",
        "Fwd IAT Mean",
        "Fwd IAT Std",
        "Fwd IAT Max",
        "Fwd IAT Min",
        "Bwd IAT Total",
        "Bwd IAT Mean",
        "Bwd IAT Std",
        "Bwd IAT Max",
        "Bwd IAT Min",
    ),
    "direction": (
        "Fwd Packets/s",
        "Bwd Packets/s",
        "Down/Up Ratio",
        "Fwd Header Length",
        "Bwd Header Length",
        "act_data_pkt_fwd",
        "min_seg_size_forward",
    ),
    "tcp_flags_window": (
        "FIN Flag Count",
        "SYN Flag Count",
        "RST Flag Count",
        "PSH Flag Count",
        "ACK Flag Count",
        "URG Flag Count",
        "CWE Flag Count",
        "ECE Flag Count",
        "Fwd PSH Flags",
        "Bwd PSH Flags",
        "Fwd URG Flags",
        "Bwd URG Flags",
        "Init_Win_bytes_forward",
        "Init_Win_bytes_backward",
        # 仅当真实 CSV 中存在 Protocol 时才会被激活；绝不伪造该字段。
        "Protocol",
    ),
    "active_idle": (
        "Active Mean",
        "Active Std",
        "Active Max",
        "Active Min",
        "Idle Mean",
        "Idle Std",
        "Idle Max",
        "Idle Min",
    ),
}

# Destination Port 只允许通过显式配置加入 direction 组，并单独禁用 log1p。
OPTIONAL_ENVIRONMENT_FEATURES: tuple[str, ...] = ("Destination Port",)

# 这些字段只用于审计、划分或调试，默认不能直接作为模型输入。
EXCLUDED_IDENTIFIER_FIELDS: tuple[str, ...] = (
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Dst Port",
    "Src IP",
    "Dst IP",
    "Src Port",
    "Timestamp",
    "Label",
    "Attempted Category",
    "Category",
)

# 常见的特征名别名。键会经过 normalize_feature_name，值必须属于注册表。
FEATURE_ALIASES: dict[str, str] = {
    "flow duration": "Flow Duration",
    "total fwd packets": "Total Fwd Packets",
    "total backward packets": "Total Backward Packets",
    "total length of fwd packets": "Total Length of Fwd Packets",
    "total length of bwd packets": "Total Length of Bwd Packets",
    "flow bytes/s": "Flow Bytes/s",
    "flow bytes per second": "Flow Bytes/s",
    "flow packets/s": "Flow Packets/s",
    "flow packets per second": "Flow Packets/s",
    "subflow fwd packets": "Subflow Fwd Packets",
    "subflow fwd bytes": "Subflow Fwd Bytes",
    "subflow bwd packets": "Subflow Bwd Packets",
    "subflow bwd bytes": "Subflow Bwd Bytes",
    "fwd packet length max": "Fwd Packet Length Max",
    "fwd packet length min": "Fwd Packet Length Min",
    "fwd packet length mean": "Fwd Packet Length Mean",
    "fwd packet length std": "Fwd Packet Length Std",
    "bwd packet length max": "Bwd Packet Length Max",
    "bwd packet length min": "Bwd Packet Length Min",
    "bwd packet length mean": "Bwd Packet Length Mean",
    "bwd packet length std": "Bwd Packet Length Std",
    "min packet length": "Min Packet Length",
    "max packet length": "Max Packet Length",
    "packet length mean": "Packet Length Mean",
    "packet length std": "Packet Length Std",
    "packet length variance": "Packet Length Variance",
    "average packet size": "Average Packet Size",
    "avg fwd segment size": "Avg Fwd Segment Size",
    "avg bwd segment size": "Avg Bwd Segment Size",
    "flow iat mean": "Flow IAT Mean",
    "flow iat std": "Flow IAT Std",
    "flow iat max": "Flow IAT Max",
    "flow iat min": "Flow IAT Min",
    "fwd iat total": "Fwd IAT Total",
    "fwd iat mean": "Fwd IAT Mean",
    "fwd iat std": "Fwd IAT Std",
    "fwd iat max": "Fwd IAT Max",
    "fwd iat min": "Fwd IAT Min",
    "bwd iat total": "Bwd IAT Total",
    "bwd iat mean": "Bwd IAT Mean",
    "bwd iat std": "Bwd IAT Std",
    "bwd iat max": "Bwd IAT Max",
    "bwd iat min": "Bwd IAT Min",
    "fwd packets/s": "Fwd Packets/s",
    "fwd packets per second": "Fwd Packets/s",
    "bwd packets/s": "Bwd Packets/s",
    "bwd packets per second": "Bwd Packets/s",
    "down/up ratio": "Down/Up Ratio",
    "fwd header length": "Fwd Header Length",
    "bwd header length": "Bwd Header Length",
    "act data pkt fwd": "act_data_pkt_fwd",
    "act_data_pkt_fwd": "act_data_pkt_fwd",
    "min seg size forward": "min_seg_size_forward",
    "fin flag count": "FIN Flag Count",
    "syn flag count": "SYN Flag Count",
    "rst flag count": "RST Flag Count",
    "psh flag count": "PSH Flag Count",
    "ack flag count": "ACK Flag Count",
    "urg flag count": "URG Flag Count",
    "cwe flag count": "CWE Flag Count",
    "ece flag count": "ECE Flag Count",
    "fwd psh flags": "Fwd PSH Flags",
    "bwd psh flags": "Bwd PSH Flags",
    "fwd urg flags": "Fwd URG Flags",
    "bwd urg flags": "Bwd URG Flags",
    "init win bytes forward": "Init_Win_bytes_forward",
    "init_win_bytes_forward": "Init_Win_bytes_forward",
    "init win bytes backward": "Init_Win_bytes_backward",
    "init_win_bytes_backward": "Init_Win_bytes_backward",
    "protocol": "Protocol",
    "destination port": "Destination Port",
    "active mean": "Active Mean",
    "active std": "Active Std",
    "active max": "Active Max",
    "active min": "Active Min",
    "idle mean": "Idle Mean",
    "idle std": "Idle Std",
    "idle max": "Idle Max",
    "idle min": "Idle Min",
    # ---- CSE-CIC-IDS2018 的缩写列名 -> 2017 规范字段 ----
    "tot fwd pkts": "Total Fwd Packets",
    "tot bwd pkts": "Total Backward Packets",
    "totlen fwd pkts": "Total Length of Fwd Packets",
    "totlen bwd pkts": "Total Length of Bwd Packets",
    "flow byts/s": "Flow Bytes/s",
    "flow pkts/s": "Flow Packets/s",
    "subflow fwd pkts": "Subflow Fwd Packets",
    "subflow fwd byts": "Subflow Fwd Bytes",
    "subflow bwd pkts": "Subflow Bwd Packets",
    "subflow bwd byts": "Subflow Bwd Bytes",
    "fwd pkt len max": "Fwd Packet Length Max",
    "fwd pkt len min": "Fwd Packet Length Min",
    "fwd pkt len mean": "Fwd Packet Length Mean",
    "fwd pkt len std": "Fwd Packet Length Std",
    "bwd pkt len max": "Bwd Packet Length Max",
    "bwd pkt len min": "Bwd Packet Length Min",
    "bwd pkt len mean": "Bwd Packet Length Mean",
    "bwd pkt len std": "Bwd Packet Length Std",
    "pkt len min": "Min Packet Length",
    "pkt len max": "Max Packet Length",
    "pkt len mean": "Packet Length Mean",
    "pkt len std": "Packet Length Std",
    "pkt len var": "Packet Length Variance",
    "pkt size avg": "Average Packet Size",
    "fwd seg size avg": "Avg Fwd Segment Size",
    "bwd seg size avg": "Avg Bwd Segment Size",
    "fwd iat tot": "Fwd IAT Total",
    "bwd iat tot": "Bwd IAT Total",
    "fwd pkts/s": "Fwd Packets/s",
    "bwd pkts/s": "Bwd Packets/s",
    "fwd header len": "Fwd Header Length",
    "bwd header len": "Bwd Header Length",
    "fwd act data pkts": "act_data_pkt_fwd",
    "fwd seg size min": "min_seg_size_forward",
    "fin flag cnt": "FIN Flag Count",
    "syn flag cnt": "SYN Flag Count",
    "rst flag cnt": "RST Flag Count",
    "psh flag cnt": "PSH Flag Count",
    "ack flag cnt": "ACK Flag Count",
    "urg flag cnt": "URG Flag Count",
    "ece flag cnt": "ECE Flag Count",
    "init fwd win byts": "Init_Win_bytes_forward",
    "init bwd win byts": "Init_Win_bytes_backward",
}

TIMESTAMP_ALIASES: tuple[str, ...] = (
    "timestamp",
    "time stamp",
    "time",
    "datetime",
    "date time",
    "flow start time",
    "start time",
)

LABEL_ALIASES: dict[str, str] = {
    "benign": "BENIGN",
    "normal": "BENIGN",
    "dos hulk": "DoS Hulk",
    "ddos": "DDoS",
    "portscan": "PortScan",
    "port scan": "PortScan",
    "ftp patator": "FTP-Patator",
    "ftp-patator": "FTP-Patator",
    "ssh patator": "SSH-Patator",
    "ssh-patator": "SSH-Patator",
    "dos goldeneye": "DoS GoldenEye",
    "dos golden eye": "DoS GoldenEye",
    "dos slowhttptest": "DoS Slowhttptest",
    "dos slow http test": "DoS Slowhttptest",
    "slowhttptest": "DoS Slowhttptest",
    "bot": "Bot",
    "web attack brute force": "Web Attack-Brute Force",
    "web attack-brute force": "Web Attack-Brute Force",
    "web attack xss": "Web Attack-XSS",
    "web attack-xss": "Web Attack-XSS",
    "web attack sql injection": "Web Attack-Sql Injection",
    "infiltration": "Infiltration",
    "heartbleed": "Heartbleed",
    "dos slowloris": "DoS slowloris",
    "dos slow loris": "DoS slowloris",
    "slowloris": "DoS slowloris",
}


# ---------------------------------------------------------------------------
# 文本规范化与名称映射
# ---------------------------------------------------------------------------

_DASH_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
        "\uff0d": "-",
        "\u00ad": "-",
    }
)


def normalize_feature_name(name: str) -> str:
    """规范化 CSV 列名（保留斜杠和点，以区分潜在重复字段）。

    规则：Unicode NFKC、去除首尾空白、下划线转空格、压缩空白、小写。
    该函数不删除标点，因此不会把 ``Fwd Header Length.1`` 与
    ``Fwd Header Length`` 混为同一个真实字段；重复字段通过 CSV 原始表头位置
    单独检测。
    """

    if not isinstance(name, str):
        raise TypeError(f"列名必须是字符串，收到 {type(name)!r}")
    text = unicodedata.normalize("NFKC", name).translate(_DASH_TRANSLATION)
    text = text.replace("\ufeff", "").replace("\ufffd", " ")
    text = text.replace("_", " ").replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def normalize_label_text(label: str) -> str:
    """标签的激进规范化：所有非字母数字字符视为分隔符。

    该规则兼容 CIC-IDS2017 不同副本中的 Unicode 破折号、替换字符、连字符、
    多空格以及连接符差异。规范化仅用于标签匹配，不改变模型输入特征。
    """

    if not isinstance(label, str):
        raise TypeError(f"标签必须是字符串，收到 {type(label)!r}")
    text = unicodedata.normalize("NFKC", label).translate(_DASH_TRANSLATION)
    text = text.replace("\ufeff", " ").replace("\ufffd", " ")
    text = text.replace("-", " ").replace("/", " ")
    text = re.sub(r"[^0-9A-Za-z]+", " ", text).strip().lower()
    return re.sub(r"\s+", " ", text)


def _build_feature_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for group in GROUP_ORDER:
        for feature in GROUP_FEATURES[group]:
            key = normalize_feature_name(feature)
            if key in lookup and lookup[key] != feature:
                raise RuntimeError(f"特征注册表存在归一化冲突：{key!r}")
            lookup[key] = feature
    for alias, canonical in FEATURE_ALIASES.items():
        canonical_set = {f for g in GROUP_ORDER for f in GROUP_FEATURES[g]}
        canonical_set.update(OPTIONAL_ENVIRONMENT_FEATURES)
        if canonical not in canonical_set:
            raise RuntimeError(f"特征别名指向未注册字段：{alias!r} -> {canonical!r}")
        key = normalize_feature_name(alias)
        existing = lookup.get(key)
        if existing is not None and existing != canonical:
            raise RuntimeError(
                f"特征别名归一化冲突：{alias!r} 同时指向 {existing!r} 与 {canonical!r}"
            )
        lookup[key] = canonical
    return lookup


FEATURE_LOOKUP: dict[str, str] = _build_feature_lookup()
CANONICAL_FEATURES: tuple[str, ...] = tuple(
    feature for group in GROUP_ORDER for feature in GROUP_FEATURES[group]
)
FEATURE_TO_GROUP: dict[str, str] = {
    feature: group for group in GROUP_ORDER for feature in GROUP_FEATURES[group]
}
LABEL_ALIASES_2018: dict[str, str] = {
    "benign": "Benign",
    # 官方拼写是 Infilteration；部分副本写成 Infiltration，统一到官方名。
    "infiltration": "Infilteration",
}


def _build_label_lookup(
    labels: Sequence[str], aliases: Mapping[str, str]
) -> dict[str, str]:
    """为单个数据集构建 规范化标签 -> 规范标签 的查表。

    别名必须指向该数据集自身的规范类别，避免跨数据集污染。
    """

    lookup = {normalize_label_text(label): label for label in labels}
    label_set = set(labels)
    for alias, canonical in aliases.items():
        if canonical not in label_set:
            raise RuntimeError(
                f"标签别名指向不属于该数据集的类别：{alias!r} -> {canonical!r}"
            )
        key = normalize_label_text(alias)
        existing = lookup.get(key)
        if existing is not None and existing != canonical:
            raise RuntimeError(
                f"标签别名冲突：{alias!r} 同时指向 {existing!r} 与 {canonical!r}"
            )
        lookup[key] = canonical
    return lookup


DATASET_LABEL_LOOKUP: dict[str, dict[str, str]] = {
    "CICIDS2017": _build_label_lookup(ALL_CICIDS2017_LABELS, LABEL_ALIASES),
    "CICIDS2018": _build_label_lookup(CICIDS2018_LABELS, LABEL_ALIASES_2018),
}

# 默认（未指定数据集时）保持 2017 语义，兼容既有调用与测试。
LABEL_LOOKUP: dict[str, str] = DATASET_LABEL_LOOKUP["CICIDS2017"]

# 自检：每个特征最多属于一个组。
if len(FEATURE_TO_GROUP) != len(CANONICAL_FEATURES):
    raise RuntimeError("特征注册表自检失败：存在重复字段或跨组字段。")


def canonicalize_label(raw_label: str, dataset: str | None = None) -> str | None:
    """将原始标签映射到规范类别名；无法识别时返回 None。

    ``dataset`` 指定时只在该数据集的类别表内匹配，避免 2017/2018 的同名
    概念（如 Benign/BENIGN）互相污染。未指定时沿用 CICIDS2017 语义。
    """

    key = normalize_label_text(raw_label)
    if dataset is None:
        return LABEL_LOOKUP.get(key)
    if dataset not in DATASET_LABEL_LOOKUP:
        raise ValueError(
            f"未知数据集 {dataset!r}，可选：{sorted(DATASET_LABEL_LOOKUP)}"
        )
    return DATASET_LABEL_LOOKUP[dataset].get(key)


def resolve_protocol(
    protocol: str,
    rotation: int = 0,
    known_classes: Iterable[str] | None = None,
    unknown_classes: Iterable[str] | None = None,
    dataset: str = "CICIDS2017",
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, Any]]:
    """解析开集协议，返回已知类、未知类及供审计使用的协议元数据。"""

    protocol = protocol.upper()
    if dataset not in PROTOCOL_DEFINITIONS_BY_DATASET:
        raise ValueError(
            f"未知数据集 {dataset!r}，可选：{sorted(PROTOCOL_DEFINITIONS_BY_DATASET)}"
        )
    definitions = PROTOCOL_DEFINITIONS_BY_DATASET[dataset]
    if protocol not in definitions:
        raise ValueError(f"未知协议 {protocol!r}，可选：{sorted(definitions)}")

    dataset_labels = DATASET_LABELS[dataset]
    definition = definitions[protocol]
    rotation_info: int | None = None
    if known_classes is None:
        resolved_known = tuple(definition["known"])
    else:
        resolved_known = tuple(known_classes)

    if unknown_classes is not None:
        resolved_unknown = tuple(unknown_classes)
        rotation_info: int | None = None
    elif protocol == "B":
        rotations: dict[int, tuple[str, ...]] = definition["unknown_by_rotation"]
        if rotation not in rotations:
            raise ValueError(
                f"Protocol B rotation={rotation} 不存在，可选 {sorted(rotations)}"
            )
        resolved_unknown = tuple(rotations[rotation])
        rotation_info = rotation
    else:
        resolved_unknown = tuple(definition["unknown"])

    if not resolved_known:
        raise ValueError("已知类集合不能为空。")
    if not resolved_unknown:
        raise ValueError("未知类集合不能为空。")
    if len(set(resolved_known)) != len(resolved_known):
        raise ValueError("已知类集合中存在重复项。")
    if len(set(resolved_unknown)) != len(resolved_unknown):
        raise ValueError("未知类集合中存在重复项。")
    overlap = set(resolved_known).intersection(resolved_unknown)
    if overlap:
        raise ValueError(f"已知类和未知类重叠，违反开集隔离：{sorted(overlap)}")

    recognized = set(dataset_labels)
    unrecognized_known = [c for c in resolved_known if c not in recognized]
    unrecognized_unknown = [c for c in resolved_unknown if c not in recognized]
    if unrecognized_known or unrecognized_unknown:
        raise ValueError(
            "协议中存在无法识别的规范类别；禁止静默忽略。"
            f" dataset={dataset}"
            f" known={unrecognized_known}, unknown={unrecognized_unknown}"
        )

    unknown_set = set(resolved_unknown)
    known_set = set(resolved_known)
    # 按稳定且可复现的规范顺序重新排列，但保持集合完全等价。
    resolved_known = tuple(c for c in dataset_labels if c in known_set)
    resolved_unknown = tuple(c for c in dataset_labels if c in unknown_set)
    if known_set != set(resolved_known) or unknown_set != set(resolved_unknown):
        raise RuntimeError("协议类别排序时发生静默丢失，拒绝继续。")

    configured_excluded = tuple(
        c for c in dataset_labels if c not in known_set and c not in unknown_set
    )
    return resolved_known, resolved_unknown, {
        "dataset": dataset,
        "protocol": protocol,
        "rotation": rotation_info,
        "description": definition["description"],
        "known_classes": list(resolved_known),
        "unknown_classes": list(resolved_unknown),
        "configured_but_excluded_classes": list(configured_excluded),
    }


# ---------------------------------------------------------------------------
# 运行配置
# ---------------------------------------------------------------------------


@dataclass
class ExperimentConfig:
    """一次开集实验的完整可序列化配置。"""

    data_dir: Path = field(default_factory=lambda: Path("data/raw"))
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    dataset: str = "CICIDS2017"
    protocol: str = "A"
    rotation: int = 0
    known_classes: tuple[str, ...] | None = None
    unknown_classes: tuple[str, ...] | None = None
    seed: int = 42

    # 数据清洗与防泄漏划分
    split_strategy: str = "group"  # group | random | temporal
    group_key: str = "time"  # time | feature（feature = 相同特征向量强制同组）
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    proxy_block_rows: int = 1024
    group_time_bin_seconds: int = 30
    allow_missing_groups: bool = False
    include_destination_port: bool = False
    use_log1p: bool = True
    log1p_mode: str = "auto"  # auto | none | all_nonnegative
    log1p_skew_threshold: float = 1.0
    duplicate_conflict_policy: str = "drop"  # drop | error
    min_train_per_class: int = 2
    min_val_per_class: int = 2
    min_test_per_class: int = 1
    balance_strategy: str = "weighted_sampler"  # weighted_sampler | class_weight | none
    num_workers: int = 0
    pin_memory: bool = True
    # False 时 prepare 仅物化 train/val；评测前再 materialize_test_splits。
    materialize_test_splits: bool = True

    # 模型
    group_embed_dim: int = 64
    attention_heads: int = 4
    mita_landmarks: int = 2
    mita_topk: int = 2
    latent_dim: int = 128
    dropout: float = 0.1
    evidence_scale: float = 64.0
    temperature: float = 0.5
    log_evidence_min: float = -60.0
    # 原型模式：single = 每类一个原型；mixture = 每类 M 个子原型
    prototype_mode: str = "single"
    num_subprototypes: int = 8

    # 损失
    lambda_kl: float = 0.01
    lambda_sep: float = 0.05
    lambda_comp: float = 0.1
    lambda_balance: float = 0.01
    kl_anneal_epochs: int = 10
    separation_margin: float = 1.0

    # 两阶段训练
    stage1_epochs: int = 10
    max_epochs: int = 100
    stage1_patience: int = 6
    patience: int = 12
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    scheduler_factor: float = 0.5
    scheduler_patience: int = 4
    scheduler_min_lr: float = 1e-6
    # 只有提升超过该阈值才算「新最佳」，避免 0.0001 级噪声反复重置早停计数。
    early_stop_min_delta: float = 0.0
    amp: bool = True
    amp_dtype: str = "auto"  # auto | fp16 | bf16
    cpu_threads: int | None = None
    deterministic: bool = False
    device: str = "auto"

    # 阈值与评测
    threshold_target: float = 0.05
    threshold_targets: tuple[float, ...] = (0.01, 0.05, 0.10)
    figure_dpi: int = 300
    make_figures: bool = True

    # Smoke test
    smoke_test: bool = False
    smoke_samples_per_class: int = 160
    smoke_unknown_samples_per_class: int = 40

    def __post_init__(self) -> None:
        self.data_dir = Path(self.data_dir)
        self.output_dir = Path(self.output_dir)
        self.dataset = str(self.dataset).upper()
        self.protocol = self.protocol.upper()
        if self.known_classes is not None:
            self.known_classes = tuple(self.known_classes)
        if self.unknown_classes is not None:
            self.unknown_classes = tuple(self.unknown_classes)
        # 未显式指定类别时，按 dataset + protocol + rotation 解析默认开集协议。
        if self.known_classes is None or self.unknown_classes is None:
            resolved_known, resolved_unknown, _ = resolve_protocol(
                self.protocol,
                rotation=self.rotation,
                known_classes=self.known_classes,
                unknown_classes=self.unknown_classes,
                dataset=self.dataset,
            )
            if self.known_classes is None:
                self.known_classes = resolved_known
            if self.unknown_classes is None:
                self.unknown_classes = resolved_unknown
        self.threshold_targets = tuple(float(v) for v in self.threshold_targets)
        self.validate()

    def validate(self) -> None:
        if self.dataset not in DATASET_LABELS:
            raise ValueError(
                f"dataset 必须是 {sorted(DATASET_LABELS)} 之一。"
            )
        if self.protocol not in PROTOCOL_DEFINITIONS_BY_DATASET[self.dataset]:
            raise ValueError(
                f"protocol 必须是 {sorted(PROTOCOL_DEFINITIONS_BY_DATASET[self.dataset])} 之一。"
            )
        if self.split_strategy not in {"group", "random", "temporal"}:
            raise ValueError("split_strategy 必须是 group、random 或 temporal。")
        if self.group_key not in {"time", "feature"}:
            raise ValueError("group_key 必须是 time 或 feature。")
        ratios = (self.train_ratio, self.val_ratio, self.test_ratio)
        if any(r <= 0 or r >= 1 for r in ratios):
            raise ValueError("train/val/test 比例必须位于 (0, 1)。")
        if abs(sum(ratios) - 1.0) > 1e-8:
            raise ValueError(f"train/val/test 比例之和必须为 1，当前 {sum(ratios)}。")
        if self.duplicate_conflict_policy not in {"drop", "error"}:
            raise ValueError("duplicate_conflict_policy 必须是 drop 或 error。")
        if self.balance_strategy not in {"weighted_sampler", "class_weight", "none"}:
            raise ValueError("balance_strategy 配置非法。")
        if self.log1p_mode not in {"auto", "none", "all_nonnegative"}:
            raise ValueError("log1p_mode 必须是 auto、none 或 all_nonnegative。")
        if self.group_embed_dim <= 0 or self.latent_dim <= 0:
            raise ValueError("模型嵌入维度必须为正整数。")
        if self.attention_heads < 1 or self.group_embed_dim % self.attention_heads != 0:
            raise ValueError("group_embed_dim 必须能被 attention_heads 整除。")
        if not 1 <= self.mita_landmarks <= len(GROUP_ORDER):
            raise ValueError("mita_landmarks 必须位于 1 到语义组数之间。")
        if not 1 <= self.mita_topk <= len(GROUP_ORDER):
            raise ValueError("mita_topk 必须位于 1 到语义组数之间。")
        if self.amp_dtype not in {"auto", "fp16", "bf16"}:
            raise ValueError("amp_dtype 必须是 auto、fp16 或 bf16。")
        if self.cpu_threads is not None and self.cpu_threads < 1:
            raise ValueError("cpu_threads 必须为正整数或 None。")
        if self.evidence_scale <= 0:
            raise ValueError("evidence_scale A 必须严格大于 0。")
        if self.prototype_mode not in {"single", "mixture"}:
            raise ValueError("prototype_mode 必须是 single 或 mixture。")
        if self.prototype_mode == "mixture" and self.num_subprototypes < 2:
            raise ValueError("mixture 模式的 num_subprototypes 至少为 2。")
        if self.lambda_balance < 0:
            raise ValueError("lambda_balance 不得为负。")
        if self.temperature <= 0:
            raise ValueError("temperature τ 必须严格大于 0。")
        if self.log_evidence_min >= 0:
            raise ValueError("log_evidence_min 必须为负值，防止证据无界膨胀。")
        for name in ("lambda_kl", "lambda_sep", "lambda_comp"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} 不得为负。")
        if self.kl_anneal_epochs <= 0:
            raise ValueError("kl_anneal_epochs 必须为正。")
        if self.stage1_epochs < 1 or self.max_epochs < 1:
            raise ValueError("训练轮数必须至少为 1。")
        if self.batch_size < 1 or self.learning_rate <= 0:
            raise ValueError("batch_size / learning_rate 配置非法。")
        if self.early_stop_min_delta < 0:
            raise ValueError("early_stop_min_delta 不得为负。")
        if not (0 <= self.threshold_target < 1):
            raise ValueError("threshold_target 必须位于 [0, 1)。")
        if any(not (0 < t < 1) for t in self.threshold_targets):
            raise ValueError("threshold_targets 必须全部位于 (0, 1)。")
        if self.threshold_target not in self.threshold_targets:
            # 允许自定义主目标，但它也必须生成报告；统一补入，避免报告缺项。
            self.threshold_targets = tuple(sorted(set(self.threshold_targets + (self.threshold_target,))))
        if self.protocol == "C" and self.split_strategy not in {"group", "random", "temporal"}:
            raise ValueError("Protocol C 的分组策略配置非法。")
        if self.seed < 0:
            raise ValueError("随机种子必须为非负整数。")

    @property
    def is_synthetic(self) -> bool:
        return bool(self.smoke_test)

    @property
    def data_source(self) -> str:
        if self.is_synthetic:
            return "SYNTHETIC_SMOKE_TEST"
        return f"{self.dataset}_REAL"

    @property
    def num_classes(self) -> int:
        return len(self.known_classes)

    @property
    def experiment_stem(self) -> str:
        rotation = f"_rot{self.rotation}" if self.protocol == "B" else ""
        label = "SYNTHETIC_SMOKE_TEST" if self.is_synthetic else self.dataset
        suffix = "_fgroup" if self.group_key == "feature" else ""
        return f"{label}_{self.protocol}{rotation}_{self.split_strategy}{suffix}"

    def to_dict(self) -> dict[str, Any]:
        """转换为可 JSON 序列化的字典。"""

        raw = asdict(self)
        for key, value in list(raw.items()):
            if isinstance(value, Path):
                raw[key] = str(value)
            elif isinstance(value, tuple):
                raw[key] = list(value)
        raw["data_source"] = self.data_source
        raw["is_synthetic"] = self.is_synthetic
        raw["loss_version"] = "edl_target_masked_kl_v2"
        return raw

    def reproducibility_metadata(self) -> dict[str, Any]:
        return {
            "config": self.to_dict(),
            "known_class_to_index": {
                label: index for index, label in enumerate(self.known_classes)
            },
            "unknown_classes_are_test_only": True,
            "unknown_label_id": -1,
            "threshold_calibration": (
                "Known-validation-only score quantile; unknown labels/scores are "
                "never read by the calibration function."
            ),
            "split_priority": (
                "timestamp/time-bin group if available; otherwise source-file + "
                "record-order contiguous block proxy. Random split is only a "
                "clearly labelled reference."
            ),
            "log1p_policy": (
                "Computed from training-known samples only after split; negative "
                "or sentinel-containing fields are never log1p-transformed."
            ),
        }


def default_config(**overrides: Any) -> ExperimentConfig:
    """创建默认配置并应用覆盖项，供测试与命令行使用。

    类别解析已由 ``ExperimentConfig.__post_init__`` 按 dataset 完成，
    这里只做创建与校验。
    """

    return ExperimentConfig(**overrides)


__all__ = [
    "ALL_CICIDS2017_LABELS",
    "CANONICAL_FEATURES",
    "CICIDS2018_KNOWN_CLASSES",
    "CICIDS2018_LABELS",
    "CICIDS2018_UNKNOWN_CLASSES",
    "DATASET_LABELS",
    "DATASET_LABEL_LOOKUP",
    "DEFAULT_KNOWN_CLASSES",
    "DEFAULT_SEEDS",
    "DEFAULT_UNKNOWN_CLASSES",
    "EXCLUDED_IDENTIFIER_FIELDS",
    "ExperimentConfig",
    "FEATURE_ALIASES",
    "FEATURE_LOOKUP",
    "FEATURE_TO_GROUP",
    "GROUP_DISPLAY_NAMES",
    "GROUP_FEATURES",
    "GROUP_ORDER",
    "LABEL_LOOKUP",
    "OPTIONAL_ENVIRONMENT_FEATURES",
    "PROTOCOL_B_UNKNOWN_ROTATIONS",
    "PROTOCOL_DEFINITIONS",
    "PROTOCOL_DEFINITIONS_2018",
    "PROTOCOL_DEFINITIONS_BY_DATASET",
    "canonicalize_label",
    "default_config",
    "normalize_feature_name",
    "normalize_label_text",
    "resolve_protocol",
]
