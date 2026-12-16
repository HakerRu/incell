"""Turn the answers of the "Оценить объяснение" form into docs/USER_TESTING_RESULTS.md.

Run from the repository root after the testing sessions:
    python -m scripts.user_testing_report

Reads data/user_tests.csv (written by POST /api/feedback, see src/user_feedback.py).
A participant "named" a factor when their own words contain a keyword of it. The keywords are
simple, so rows where the automatic match may be wrong are listed for manual checking.
"""

from __future__ import annotations

import csv
import re
import sys
from datetime import date
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.policy import FACTOR_NAMES  # noqa: E402
from src.user_feedback import USER_TESTS_PATH  # noqa: E402

OUT_PATH = ROOT / "docs" / "USER_TESTING_RESULTS.md"
H1_TARGET = 0.8   # share of participants who name >= 2 of the top-3 factors
H2_TARGET = 4.0   # mean clarity, 1-5

# Keywords per feature (lower case). Plain strings are substrings; numbers must stand alone,
# so "300 000" is not read as "30".
KEYWORDS: dict[str, tuple[str, ...]] = {
    "RevolvingUtilizationOfUnsecuredLines": ("карт", "кредитк", "лимит"),
    "NumberOfTime30-59DaysPastDueNotWorse": ("30", "59"),
    "DebtRatio": ("долг", "нагрузк"),
    "MonthlyIncome": ("доход", "зарплат", "заработ"),
    "NumberOfOpenCreditLinesAndLoans": ("открыт", "много кредит", "количество кредит", "число кредит"),
    "NumberOfTimes90DaysLate": ("90", "три месяц", "3 месяц"),
    "NumberRealEstateLoansOrLines": ("ипотек", "недвижим"),
    "NumberOfTime60-89DaysPastDueNotWorse": ("60", "89", "два месяц", "2 месяц"),
    "NumberOfDependents": ("иждивен", "детей", "дети", "ребен", "ребён"),
}
DELINQUENCY = ("NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTimes90DaysLate",
               "NumberOfTime60-89DaysPastDueNotWorse")
GENERIC_DELINQUENCY = ("просроч", "задерж", "не платил", "не вовремя")
FEATURE_BY_NAME = {name: feature for feature, names in FACTOR_NAMES.items() for name in names.values()}


def _has(text: str, keyword: str) -> bool:
    if keyword.isdigit():
        return re.search(rf"(?<!\d){keyword}(?!\d)", text) is not None
    return keyword in text


def match(reasons: str, factors: list[str]) -> dict:
    """How many of the shown factors the participant named in their own words."""
    text = reasons.lower()
    features = [FEATURE_BY_NAME[f] for f in factors if f in FEATURE_BY_NAME]
    named = {f for f in features if any(_has(text, k) for k in KEYWORDS[f])}
    unnamed_late = [f for f in features if f in DELINQUENCY and f not in named]
    ambiguous = False
    if unnamed_late and any(k in text for k in GENERIC_DELINQUENCY):
        # "просрочки" without a period names one delinquency factor; with two of them shown
        # the participant may have meant both, so a person has to look at it.
        named.add(unnamed_late[0])
        ambiguous = len(unnamed_late) > 1
    return {"named": len(named), "ambiguous": ambiguous}


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _mean(values: list[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def summarize(rows: list[dict]) -> dict:
    ok, total, manual, pairs = 0, 0, [], []
    for i, row in enumerate(rows, 1):
        factors = [f for f in row["factors"].split("; ") if f]
        if row.get("trust_without_explanation"):
            pairs.append((int(row["trust"]), int(row["trust_without_explanation"])))
        if not factors:
            continue  # nothing was shown (review): the participant had no factors to name
        need = min(2, len(factors))
        m = match(row["reasons"], factors)
        total += 1
        ok += m["named"] >= need
        if m["ambiguous"] or (m["named"] < need and row["reasons"].strip()):
            manual.append({"row": i, "factors": factors, "reasons": row["reasons"], "named": m["named"]})
    return {
        "n": len(rows),
        "clarity": _mean([int(r["clarity"]) for r in rows]),
        "trust": _mean([int(r["trust"]) for r in rows]),
        "named": {"ok": ok, "total": total},
        "paired": {"n": len(pairs), "with": _mean([a for a, _ in pairs]), "without": _mean([b for _, b in pairs])},
        "manual": manual,
    }


def _num(value: Optional[float]) -> str:
    return "—" if value is None else f"{value:.2f}".replace(".", ",")


def _verdict(ok: Optional[bool]) -> str:
    return "нет данных" if ok is None else ("подтверждена" if ok else "не подтверждена")


def render(s: dict) -> str:
    named, paired = s["named"], s["paired"]
    share = named["ok"] / named["total"] if named["total"] else None
    h1 = None if share is None else share >= H1_TARGET
    h2 = None if s["clarity"] is None else s["clarity"] >= H2_TARGET
    h3 = None if not paired["n"] else paired["with"] > paired["without"]
    share_text = "—" if share is None else f"{share * 100:.0f}% ({named['ok']}/{named['total']})"
    lines = [
        "# Результаты пользовательского тестирования",
        "",
        "> Файл создан скриптом `python -m scripts.user_testing_report` из data/user_tests.csv "
        "(ответы формы «Оценить объяснение»). Числа не редактируются вручную. Протокол — docs/USER_TESTING.md.",
        "",
        f"- Дата отчёта: {date.today().isoformat()}",
        f"- Участников: {s['n']}",
        "",
        "| Гипотеза | Критерий | Результат | Вывод |",
        "| --- | --- | --- | --- |",
        f"| H1: участник своими словами называет ≥ 2 из 3 главных причин | ≥ {H1_TARGET * 100:.0f}% участников | "
        f"{share_text} | {_verdict(h1)} |",
        f"| H2: объяснение понятно | средняя оценка ≥ {_num(H2_TARGET)} из 5 | {_num(s['clarity'])} | {_verdict(h2)} |",
        f"| H3: объяснению доверяют больше, чем отказу без объяснения | доверие выше (те же участники, "
        f"n = {paired['n']}) | {_num(paired['with'])} против {_num(paired['without'])} | {_verdict(h3)} |",
        "",
        f"Среднее доверие к объяснению по всем участникам: {_num(s['trust'])} из 5.",
        "",
        "H1 считается автоматически по ключевым словам каждого фактора (scripts/user_testing_report.py). "
        "Строки, где совпадение могло быть определено неверно, перечислены ниже: их проверяет человек, "
        "и исправленный итог записывается в docs/USER_TESTING.md.",
        "",
        "## Требуют ручной проверки",
        "",
    ]
    if not s["manual"]:
        lines.append("Нет.")
    else:
        lines += ["| Строка | Показанные факторы | Ответ участника | Найдено автоматически |", "| --- | --- | --- | --- |"]
        for r in s["manual"]:
            reasons = r["reasons"].replace("|", "/").replace("\n", " ")
            lines.append(f"| {r['row']} | {'; '.join(r['factors'])} | {reasons} | {r['named']} |")
    return "\n".join(lines) + "\n"


def main(csv_path: Path = USER_TESTS_PATH, out_path: Path = OUT_PATH) -> int:
    if not csv_path.exists():
        print(f"{csv_path} не найден: ответов пока нет. Проведите сессии по docs/USER_TESTING.md.")
        return 1
    summary = summarize(load(csv_path))
    out_path.write_text(render(summary), encoding="utf-8")
    print(f"Записан {out_path}. Участников: {summary['n']}.")
    for r in summary["manual"]:
        print(f"Проверить вручную, строка {r['row']}: {r['reasons']!r} (факторы: {'; '.join(r['factors'])})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
