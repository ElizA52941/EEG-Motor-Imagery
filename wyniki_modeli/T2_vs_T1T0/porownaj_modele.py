#!/usr/bin/env python3
"""Porównuje wszystkie eksperymenty klasyfikacyjne zapisane w katalogu wyników.

Skrypt automatycznie wyszukuje pliki ``predykcje_epok.csv``, oblicza metryki
dla klasy dodatniej T2 (domyślnie etykieta 2) i tworzy:

* zbiorczy plik CSV ze szczegółowymi wynikami,
* tabelę Markdown z precision, recall, F1, TP, TN, FP i FN,
* PNG z macierzami pomyłek wszystkich modeli,
* tę samą tabelę wypisaną w terminalu.

Do obliczeń tabelarycznych używana jest biblioteka standardowa Pythona.
Do utworzenia PNG wymagany jest pakiet ``matplotlib``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import textwrap
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PREDICTIONS_FILENAME = "predykcje_epok.csv"
MANIFEST_FILENAME = "manifest_modelu.json"
TRUE_VALUES = {"1", "true", "yes", "y", "tak"}


@dataclass(frozen=True)
class BinaryMetrics:
    tn: int
    fp: int
    fn: int
    tp: int

    @property
    def n(self) -> int:
        return self.tn + self.fp + self.fn + self.tp

    @property
    def precision(self) -> float:
        return safe_divide(self.tp, self.tp + self.fp)

    @property
    def recall(self) -> float:
        return safe_divide(self.tp, self.tp + self.fn)

    @property
    def f1(self) -> float:
        return safe_divide(2 * self.precision * self.recall, self.precision + self.recall)

    @property
    def specificity(self) -> float:
        return safe_divide(self.tn, self.tn + self.fp)

    @property
    def accuracy(self) -> float:
        return safe_divide(self.tp + self.tn, self.n)

    @property
    def balanced_accuracy(self) -> float:
        return (self.recall + self.specificity) / 2


def safe_divide(numerator: float, denominator: float) -> float:
    """Zwraca 0 dla niezdefiniowanej metryki, jak zero_division=0 w sklearn."""

    return numerator / denominator if denominator else 0.0


def canonical_label(value: object) -> str:
    """Ujednolica np. etykiety ``2`` i ``2.0`` bez zmiany nazw tekstowych."""

    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    if number.is_integer():
        return str(int(number))
    return text


def calculate_metrics(pairs: Iterable[tuple[str, str]], positive_label: str) -> BinaryMetrics:
    tn = fp = fn = tp = 0
    for y_true, y_pred in pairs:
        true_positive = y_true == positive_label
        predicted_positive = y_pred == positive_label
        if true_positive and predicted_positive:
            tp += 1
        elif true_positive:
            fn += 1
        elif predicted_positive:
            fp += 1
        else:
            tn += 1
    return BinaryMetrics(tn=tn, fp=fp, fn=fn, tp=tp)


def mean_and_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return statistics.mean(values), std


def load_manifest(result_dir: Path) -> dict[str, object]:
    path = result_dir / MANIFEST_FILENAME
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        print(f"OSTRZEŻENIE: nie można odczytać {path}: {error}", file=sys.stderr)
        return {}
    return data if isinstance(data, dict) else {}


def infer_metadata(root: Path, result_dir: Path, manifest: dict[str, object]) -> dict[str, str]:
    relative_parts = result_dir.relative_to(root).parts
    algorithm = str(manifest.get("model") or (relative_parts[0] if relative_parts else result_dir.name))
    dataset_id = str(manifest.get("dataset_id") or (relative_parts[1] if len(relative_parts) > 1 else ""))
    experiment_id = str(manifest.get("experiment_id") or "")

    variant_parts: tuple[str, ...]
    if dataset_id and dataset_id in relative_parts:
        dataset_index = relative_parts.index(dataset_id)
        variant_parts = relative_parts[dataset_index + 1 :]
    elif len(relative_parts) > 2:
        variant_parts = relative_parts[2:]
    else:
        variant_parts = relative_parts[1:]

    variant = "/".join(variant_parts) or experiment_id or "bazowy"
    return {
        "algorithm": algorithm,
        "variant": variant,
        "dataset_id": dataset_id,
        "experiment_id": experiment_id,
    }


def read_predictions(
    path: Path,
    *,
    include_augmented: bool,
) -> tuple[list[tuple[str, str]], dict[str, list[tuple[str, str]]], set[str], int]:
    all_pairs: list[tuple[str, str]] = []
    pairs_by_subject: dict[str, list[tuple[str, str]]] = defaultdict(list)
    labels: set[str] = set()
    skipped_augmented = 0

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        missing = {"y_true", "y_pred"} - fieldnames
        if missing:
            missing_text = ", ".join(sorted(missing))
            raise ValueError(f"brak wymaganych kolumn: {missing_text}")

        subject_column = "test_subject" if "test_subject" in fieldnames else None
        for row_number, row in enumerate(reader, start=2):
            if not include_augmented and "is_augmented" in fieldnames:
                if str(row.get("is_augmented", "")).strip().lower() in TRUE_VALUES:
                    skipped_augmented += 1
                    continue

            raw_true = row.get("y_true", "")
            raw_pred = row.get("y_pred", "")
            if raw_true is None or raw_pred is None or not str(raw_true).strip() or not str(raw_pred).strip():
                raise ValueError(f"pusta etykieta y_true/y_pred w wierszu {row_number}")

            y_true = canonical_label(raw_true)
            y_pred = canonical_label(raw_pred)
            subject = str(row.get(subject_column, "wszyscy")) if subject_column else "wszyscy"
            pair = (y_true, y_pred)
            all_pairs.append(pair)
            pairs_by_subject[subject].append(pair)
            labels.update(pair)

    if not all_pairs:
        raise ValueError("brak predykcji po zastosowaniu filtrów")
    return all_pairs, dict(pairs_by_subject), labels, skipped_augmented


def analyze_experiment(
    root: Path,
    predictions_path: Path,
    *,
    positive_label: str,
    include_augmented: bool,
) -> dict[str, object]:
    result_dir = predictions_path.parent
    manifest = load_manifest(result_dir)
    metadata = infer_metadata(root, result_dir, manifest)
    pairs, pairs_by_subject, labels, skipped_augmented = read_predictions(
        predictions_path,
        include_augmented=include_augmented,
    )

    if positive_label not in labels:
        raise ValueError(
            f"etykieta dodatnia {positive_label!r} nie występuje w danych; "
            f"znalezione etykiety: {', '.join(sorted(labels))}"
        )

    pooled = calculate_metrics(pairs, positive_label)
    per_subject = [
        calculate_metrics(subject_pairs, positive_label)
        for subject_pairs in pairs_by_subject.values()
    ]
    precision_mean, precision_std = mean_and_std([metric.precision for metric in per_subject])
    recall_mean, recall_std = mean_and_std([metric.recall for metric in per_subject])
    f1_mean, f1_std = mean_and_std([metric.f1 for metric in per_subject])

    return {
        **metadata,
        "n_subjects": len(pairs_by_subject),
        "n_samples": pooled.n,
        "positive_label": positive_label,
        "labels_found": "/".join(sorted(labels)),
        # Krótkie nazwy odnoszą się do wszystkich epok razem i dlatego są
        # bezpośrednio zgodne z TP, TN, FP i FN w tej samej tabeli.
        "precision": pooled.precision,
        "recall": pooled.recall,
        "f1": pooled.f1,
        "precision_subject_mean": precision_mean,
        "precision_subject_std": precision_std,
        "recall_subject_mean": recall_mean,
        "recall_subject_std": recall_std,
        "f1_subject_mean": f1_mean,
        "f1_subject_std": f1_std,
        "precision_pooled": pooled.precision,
        "recall_pooled": pooled.recall,
        "f1_pooled": pooled.f1,
        "accuracy_pooled": pooled.accuracy,
        "balanced_accuracy_pooled": pooled.balanced_accuracy,
        "tn": pooled.tn,
        "fp": pooled.fp,
        "fn": pooled.fn,
        "tp": pooled.tp,
        "skipped_augmented": skipped_augmented,
        "source_file": predictions_path.relative_to(root).as_posix(),
    }


def format_metric(value: object) -> str:
    return f"{float(value):.4f}"


def markdown_table(results: list[dict[str, object]]) -> str:
    headers = [
        "Pozycja",
        "Algorytm",
        "Wariant",
        "Osoby",
        "Próbki",
        "Precision",
        "Recall",
        "F1",
        "TP",
        "TN",
        "FP",
        "FN",
    ]
    rows = []
    for result in results:
        rows.append(
            [
                str(result["rank"]),
                str(result["algorithm"]),
                str(result["variant"]),
                str(result["n_subjects"]),
                str(result["n_samples"]),
                format_metric(result["precision"]),
                format_metric(result["recall"]),
                format_metric(result["f1"]),
                str(result["tp"]),
                str(result["tn"]),
                str(result["fp"]),
                str(result["fn"]),
            ]
        )

    def escape(value: str) -> str:
        return value.replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(escape(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(escape(value) for value in row) + " |" for row in rows)
    return "\n".join(lines) + "\n"


def write_csv(path: Path, results: list[dict[str, object]], delimiter: str) -> None:
    fieldnames = [
        "rank",
        "algorithm",
        "variant",
        "n_subjects",
        "n_samples",
        "positive_label",
        "labels_found",
        "precision",
        "recall",
        "f1",
        "tp",
        "tn",
        "fp",
        "fn",
        "dataset_id",
        "experiment_id",
        "precision_subject_mean",
        "precision_subject_std",
        "recall_subject_mean",
        "recall_subject_std",
        "f1_subject_mean",
        "f1_subject_std",
        "precision_pooled",
        "recall_pooled",
        "f1_pooled",
        "accuracy_pooled",
        "balanced_accuracy_pooled",
        "skipped_augmented",
        "source_file",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter=delimiter)
        writer.writeheader()
        writer.writerows({name: row[name] for name in fieldnames} for row in results)


def model_display_name(result: dict[str, object]) -> str:
    algorithm = str(result["algorithm"])
    variant = str(result["variant"])
    experiment_id = str(result["experiment_id"])
    if variant in {"bazowy", experiment_id}:
        return algorithm
    wrapped_variant = "\n".join(textwrap.wrap(variant, width=35, break_long_words=False))
    return f"{algorithm}\n{wrapped_variant}"


def confusion_percentages(result: dict[str, object]) -> list[list[float]]:
    """Macierz procentów z normalizacją względem klasy rzeczywistej."""

    tn = int(result["tn"])
    fp = int(result["fp"])
    fn = int(result["fn"])
    tp = int(result["tp"])
    return [
        [100 * safe_divide(tn, tn + fp), 100 * safe_divide(fp, tn + fp)],
        [100 * safe_divide(fn, fn + tp), 100 * safe_divide(tp, fn + tp)],
    ]


def generate_confusion_matrix_png(
    path: Path,
    results: list[dict[str, object]],
    *,
    negative_name: str,
    positive_name: str,
) -> None:
    """Zapisuje siatkę macierzy TN/FP/FN/TP bez otwierania okna graficznego."""

    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as error:
        raise RuntimeError(
            "do utworzenia PNG potrzebny jest matplotlib: pip install matplotlib"
        ) from error

    n_models = len(results)
    n_columns = 3 if n_models > 4 else min(2, n_models)
    n_rows = math.ceil(n_models / n_columns)
    figure = Figure(figsize=(5.2 * n_columns, 4.4 * n_rows + 1.0), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(n_rows, n_columns, squeeze=False)
    flat_axes = list(axes.flat)
    image = None

    for axis, result in zip(flat_axes, results):
        percentages = confusion_percentages(result)
        counts = [
            [int(result["tn"]), int(result["fp"])],
            [int(result["fn"]), int(result["tp"])],
        ]
        cell_names = [["TN", "FP"], ["FN", "TP"]]
        image = axis.imshow(percentages, cmap="Blues", vmin=0, vmax=100)

        for row in range(2):
            for column in range(2):
                percent = percentages[row][column]
                count = f"{counts[row][column]:,}".replace(",", " ")
                color = "white" if percent >= 52 else "#172033"
                axis.text(
                    column,
                    row,
                    f"{cell_names[row][column]}\n{count}\n{percent:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color=color,
                )

        axis.set_xticks([0, 1], labels=[negative_name, positive_name])
        axis.set_yticks([0, 1], labels=[negative_name, positive_name])
        axis.set_xlabel("Klasa przewidziana")
        axis.set_ylabel("Klasa rzeczywista")
        axis.set_title(
            f"{model_display_name(result)}\nF1 = {float(result['f1']):.3f}; "
            f"n = {int(result['n_samples']):,}".replace(",", " "),
            fontsize=10,
        )
        for spine in axis.spines.values():
            spine.set_visible(False)

    for axis in flat_axes[n_models:]:
        axis.set_visible(False)

    figure.suptitle(
        "Porównanie macierzy pomyłek modeli\n"
        "Procent w obrębie klasy rzeczywistej; klasa dodatnia: " + positive_name,
        fontsize=15,
        fontweight="bold",
    )
    if image is not None:
        colorbar = figure.colorbar(image, ax=flat_axes[:n_models], shrink=0.55, pad=0.02)
        colorbar.set_label("Udział w klasie rzeczywistej (%)")

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")


def output_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def parse_arguments() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Porównuje wszystkie eksperymenty zawierające predykcje_epok.csv "
            "i liczy precision, recall oraz F1 dla klasy T2."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=script_dir,
        help="katalog główny wyników (domyślnie katalog skryptu)",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="porownanie_modeli.csv",
        help="docelowy CSV; ścieżka względna jest liczona od --root",
    )
    parser.add_argument(
        "--table",
        default="porownanie_modeli.md",
        help="docelowa tabela Markdown; ścieżka względna jest liczona od --root",
    )
    parser.add_argument(
        "--matrix-png",
        default="porownanie_modeli_macierze.png",
        help="docelowy PNG z macierzami; ścieżka względna jest liczona od --root",
    )
    parser.add_argument(
        "--negative-name",
        default="T1/T0",
        help="nazwa klasy negatywnej na macierzy (domyślnie T1/T0)",
    )
    parser.add_argument(
        "--positive-name",
        default="T2",
        help="nazwa klasy dodatniej na macierzy (domyślnie T2)",
    )
    parser.add_argument(
        "--positive-label",
        default="2",
        help="etykieta klasy dodatniej (domyślnie 2 = T2)",
    )
    parser.add_argument(
        "--delimiter",
        choices=(",", ";"),
        default=",",
        help="separator w wyjściowym CSV: przecinek lub średnik",
    )
    parser.add_argument(
        "--include-augmented",
        action="store_true",
        help="uwzględnij rekordy oznaczone is_augmented=true",
    )
    return parser.parse_args()


def configure_console_encoding() -> None:
    """Zapewnia poprawne wyświetlanie polskich znaków w konsoli Windows."""

    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    configure_console_encoding()
    args = parse_arguments()
    root = args.root.resolve()
    if not root.is_dir():
        print(f"BŁĄD: katalog nie istnieje: {root}", file=sys.stderr)
        return 2

    positive_label = canonical_label(args.positive_label)
    prediction_files = sorted(root.rglob(PREDICTIONS_FILENAME))
    if not prediction_files:
        print(f"BŁĄD: nie znaleziono plików {PREDICTIONS_FILENAME} w {root}", file=sys.stderr)
        return 2

    results: list[dict[str, object]] = []
    failures: list[str] = []
    for predictions_path in prediction_files:
        try:
            result = analyze_experiment(
                root,
                predictions_path,
                positive_label=positive_label,
                include_augmented=args.include_augmented,
            )
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            failures.append(f"{predictions_path.relative_to(root)}: {error}")
            continue
        results.append(result)

    if not results:
        print("BŁĄD: nie udało się przeanalizować żadnego eksperymentu.", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1

    # Ranking korzysta z F1 liczonego łącznie, ponieważ pokazane obok TP, TN,
    # FP i FN dotyczą tej samej zagregowanej macierzy pomyłek.
    results.sort(
        key=lambda row: (
            -float(row["f1"]),
            -float(row["recall"]),
            str(row["algorithm"]),
            str(row["variant"]),
        )
    )
    for rank, result in enumerate(results, start=1):
        result["rank"] = rank

    csv_path = output_path(root, args.output)
    table_path = output_path(root, args.table)
    matrix_path = output_path(root, args.matrix_png)
    write_csv(csv_path, results, args.delimiter)
    table = markdown_table(results)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(table, encoding="utf-8")
    try:
        generate_confusion_matrix_png(
            matrix_path,
            results,
            negative_name=args.negative_name,
            positive_name=args.positive_name,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"BŁĄD podczas tworzenia PNG: {error}", file=sys.stderr)
        return 1

    print(table, end="")
    print(f"\nZapisano CSV: {csv_path}")
    print(f"Zapisano tabelę: {table_path}")
    print(f"Zapisano macierze: {matrix_path}")

    subject_counts = sorted({int(row["n_subjects"]) for row in results})
    if len(subject_counts) > 1:
        print(
            "UWAGA: eksperymenty mają różną liczbę uczestników: "
            + ", ".join(str(value) for value in subject_counts)
            + ". Porównuj wyniki z uwzględnieniem kolumny n_subjects.",
            file=sys.stderr,
        )
    if failures:
        print("OSTRZEŻENIE: pominięto następujące pliki:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
