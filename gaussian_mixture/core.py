"""One-dimensional Gaussian mixture model trained with expectation maximization."""
from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path


class DataValidationError(ValueError):
    """Raised when numeric training data is invalid."""


def load_values(path: str | Path, value_column: str = "value") -> list[float]:
    file_path = Path(path)
    if not file_path.exists():
        raise DataValidationError(f"input file does not exist: {file_path}")
    with file_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or value_column not in reader.fieldnames:
            raise DataValidationError(f"CSV must contain a '{value_column}' column")
        values: list[float] = []
        for line_number, row in enumerate(reader, start=2):
            try:
                value = float((row[value_column] or "").strip())
            except (TypeError, ValueError) as error:
                raise DataValidationError(f"invalid numeric value on line {line_number}") from error
            if not math.isfinite(value):
                raise DataValidationError(f"non-finite value on line {line_number}")
            values.append(value)
    if len(values) < 2:
        raise DataValidationError("at least two values are required")
    return values


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _variance(values: list[float], center: float) -> float:
    return sum((value - center) ** 2 for value in values) / len(values)


def gaussian_pdf(value: float, mean: float, variance: float) -> float:
    variance = max(variance, 1e-9)
    return math.exp(-0.5 * (value - mean) ** 2 / variance) / math.sqrt(2 * math.pi * variance)


@dataclass(frozen=True)
class Component:
    weight: float
    mean: float
    variance: float


def _initial_components(values: list[float], components: int) -> list[Component]:
    ordered = sorted(values)
    variance = max(_variance(values, _mean(values)), 1e-6)
    result = []
    for index in range(components):
        position = int((index + 0.5) * len(ordered) / components)
        position = min(len(ordered) - 1, position)
        result.append(Component(1 / components, ordered[position], variance / components))
    return result


def _responsibilities(values: list[float], model: list[Component]) -> list[list[float]]:
    rows: list[list[float]] = []
    for value in values:
        likelihoods = [component.weight * gaussian_pdf(value, component.mean, component.variance) for component in model]
        total = sum(likelihoods) or 1e-300
        rows.append([likelihood / total for likelihood in likelihoods])
    return rows


def _log_likelihood(values: list[float], model: list[Component]) -> float:
    total = 0.0
    for value in values:
        probability = sum(component.weight * gaussian_pdf(value, component.mean, component.variance) for component in model)
        total += math.log(max(probability, 1e-300))
    return total


def fit_gmm(values: list[float], components: int = 2, iterations: int = 100, tolerance: float = 1e-6) -> tuple[list[Component], list[float]]:
    if len(values) < 2:
        raise DataValidationError("at least two values are required")
    if components < 1 or components > len(values):
        raise DataValidationError("components must be between 1 and the number of values")
    if iterations < 1 or tolerance <= 0:
        raise DataValidationError("iterations must be positive and tolerance must be positive")
    model = _initial_components(values, components)
    history: list[float] = []
    previous = -math.inf
    for _ in range(iterations):
        responsibilities = _responsibilities(values, model)
        updated: list[Component] = []
        for index in range(components):
            mass = sum(row[index] for row in responsibilities)
            weight = mass / len(values)
            mean = sum(row[index] * value for row, value in zip(responsibilities, values)) / max(mass, 1e-12)
            variance = sum(row[index] * (value - mean) ** 2 for row, value in zip(responsibilities, values)) / max(mass, 1e-12)
            updated.append(Component(weight, mean, max(variance, 1e-9)))
        model = sorted(updated, key=lambda component: component.mean)
        likelihood = _log_likelihood(values, model)
        history.append(likelihood)
        if abs(likelihood - previous) < tolerance:
            break
        previous = likelihood
    return model, history


def cluster_report(values: list[float], components: int = 2, iterations: int = 100, tolerance: float = 1e-6) -> dict:
    model, history = fit_gmm(values, components, iterations, tolerance)
    assignments = []
    for value, row in zip(values, _responsibilities(values, model)):
        assignments.append({"value": value, "cluster": max(range(len(row)), key=row.__getitem__), "probabilities": [round(item, 8) for item in row]})
    return {"summary": {"observations": len(values), "components": components, "iterations": len(history), "log_likelihood": round(history[-1], 8)}, "components": [asdict(component) for component in model], "assignments": assignments}
