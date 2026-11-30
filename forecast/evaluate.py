import numpy as np


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.abs(y - yhat).sum() / np.abs(y).sum())


def mape(y: np.ndarray, yhat: np.ndarray) -> float:
    mask = y > 0  # avoid division by zero
    return float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])))


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def compute_metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    return {"WAPE": wape(y, yhat), "MAPE": mape(y, yhat), "RMSE": rmse(y, yhat)}


def format_report(results: dict) -> str:
    lines = [f"{'model':<16}{'WAPE':>8}{'MAPE':>8}{'RMSE':>8}"]
    for name, m in results.items():
        lines.append(f"{name:<16}{m['WAPE']:>8.3f}{m['MAPE']:>8.3f}{m['RMSE']:>8.3f}")
    return "\n".join(lines)
