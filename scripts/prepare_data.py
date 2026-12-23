"""Prepare generation and property-training FASTA files from local source tables."""
from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AA = set("ACDEFGHIKLMNPQRSTVWY")
RNG = random.Random(17)

AMP_JSON = Path("/home/pengshiyu/AMP_Project_Data_16633186/amp_unique_16062.json")
AMP_XLSX = Path("/home/pengshiyu/AMP_Project_Data_16633186/AMPSorter&BioToxiPept dataset.xlsx")
HEMO = Path(
    "/home/pengshiyu/peptide/M1_13090_20261217/modified_peptide_project/"
    "experiments/chapter5/runs/plugin_eval/vendor/witten/Hemolysis/Hemolytik.data"
)
EFEATURE_TRAIN = Path("/home/pengshiyu/Github/eFeature/data/amp_train.fa")
EFEATURE_TEST = Path("/home/pengshiyu/Github/eFeature/data/amp_test.fa")


def clean_seq(raw: str) -> str:
    seq = "".join(ch for ch in str(raw).upper() if ch.isalpha())
    return seq if seq and set(seq) <= AA else ""


def write_fasta(path: Path, rows: list[tuple[str, str, str | None]]) -> None:
    lines = []
    for pid, seq, label in rows:
        header = pid if label is None else f"{pid}|{label}"
        lines.append(f">{header}")
        lines.append(seq)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_fasta(path: Path) -> list[tuple[str, str, str | None]]:
    rows = []
    name = None
    seq: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if name is not None:
                label = name.rsplit("|", 1)[-1] if "|" in name else None
                pid = name.rsplit("|", 1)[0] if "|" in name else name
                cleaned = clean_seq("".join(seq))
                if cleaned:
                    rows.append((pid, cleaned, label))
            name = line[1:].strip()
            seq = []
        else:
            seq.append(line.strip())
    if name is not None:
        label = name.rsplit("|", 1)[-1] if "|" in name else None
        pid = name.rsplit("|", 1)[0] if "|" in name else name
        cleaned = clean_seq("".join(seq))
        if cleaned:
            rows.append((pid, cleaned, label))
    return rows


def hemolysis_label(text: str) -> str | None:
    value = str(text).lower()
    if any(token in value for token in ("non-hemolytic", "nonhemolytic", "0% hemoly", "0 % hemoly")):
        return "0"
    hc50 = re.search(r"hc50\s*[>=<]+\s*~?\s*([0-9.]+)", value)
    if hc50:
        number = float(hc50.group(1))
        if ">" in value or "≥" in text:
            return "0" if number >= 100 else None
        if "<" in value:
            return "1" if number <= 100 else "0"
        return "1" if number < 100 else "0"
    percent = re.search(r"([0-9.]+)\s*%\s*hemoly", value)
    if percent:
        return "1" if float(percent.group(1)) >= 10 else "0"
    if "50% hemoly" in value or ">50% hemoly" in value:
        return "1"
    return None


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)

    generate = []
    seen = set()
    if AMP_JSON.exists():
        for index, raw in enumerate(json.loads(AMP_JSON.read_text()), start=1):
            seq = clean_seq(raw)
            if seq and 8 <= len(seq) <= 40 and seq not in seen:
                seen.add(seq)
                generate.append((f"ampgen_{index}", seq, None))
    write_fasta(DATA / "amp_generate.fa", generate)

    amp_train, amp_test = [], []
    if AMP_XLSX.exists():
        import pandas as pd

        frame = pd.read_excel(AMP_XLSX, "AMP_data split")
        buckets = {"tr-AMP": [], "tr-Non-AMP": [], "te-AMP": [], "te-Non-AMP": []}
        for i, row in frame.iterrows():
            seq = clean_seq(row["Sequence"])
            tag = str(row["Dataset"])
            if seq and 5 <= len(seq) <= 64 and tag in buckets:
                buckets[tag].append(seq)
        for tag, seqs in buckets.items():
            RNG.shuffle(seqs)
            label = "1" if tag.endswith("AMP") and "Non" not in tag else "0"
            dest = amp_train if tag.startswith("tr-") else amp_test
            for j, seq in enumerate(seqs[:1800], start=1):
                dest.append((f"{tag}_{j}", seq, label))
    elif EFEATURE_TRAIN.exists():
        amp_train = parse_fasta(EFEATURE_TRAIN)
        amp_test = parse_fasta(EFEATURE_TEST)
    write_fasta(DATA / "amp_cls_train.fa", amp_train)
    write_fasta(DATA / "amp_cls_test.fa", amp_test)

    tox_train, tox_test = [], []
    if AMP_XLSX.exists():
        import pandas as pd

        frame = pd.read_excel(AMP_XLSX, "Toxin_data split")
        for i, row in frame.iterrows():
            seq = clean_seq(row["Sequence"])
            if not seq or not 5 <= len(seq) <= 64:
                continue
            label = "1" if str(row["Label"]).lower() == "toxin" else "0"
            item = (f"tox_{i+1}", seq, label)
            if str(row["Dataset"]) == "train":
                tox_train.append(item)
            elif str(row["Dataset"]) == "test":
                tox_test.append(item)
    write_fasta(DATA / "toxicity_train.fa", tox_train)
    write_fasta(DATA / "toxicity_test.fa", tox_test)

    hemo_rows = []
    if HEMO.exists():
        table = ast.literal_eval(HEMO.read_text(errors="replace"))
        for i, (raw, rec) in enumerate(table.items(), start=1):
            seq = clean_seq(raw)
            label = hemolysis_label(rec.get("hemolysis", ""))
            if seq and label is not None and 5 <= len(seq) <= 64:
                hemo_rows.append((f"hemo_{i}", seq, label))
    RNG.shuffle(hemo_rows)
    split = max(1, int(len(hemo_rows) * 0.8))
    write_fasta(DATA / "hemolysis_train.fa", hemo_rows[:split])
    write_fasta(DATA / "hemolysis_test.fa", hemo_rows[split:])

    summary = {
        "amp_generate": len(generate),
        "amp_cls_train": len(amp_train),
        "amp_cls_test": len(amp_test),
        "toxicity_train": len(tox_train),
        "toxicity_test": len(tox_test),
        "hemolysis_train": split if hemo_rows else 0,
        "hemolysis_test": max(0, len(hemo_rows) - split),
    }
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
