"""Dashboard logic with no Streamlit dependency, so it can be unit-tested.

Everything that needs a prediction goes through :class:`ApiClient` (HTTP calls to the API); the
dashboard never loads the model itself.
"""

from __future__ import annotations

import os
from typing import IO, Any

import httpx
import pandas as pd

from turborul.api.schemas import MAX_BATCH
from turborul.features.selection import FEATURE_COLS

DEFAULT_API_URL = "http://127.0.0.1:8000"
STATUS_COLORS = {"healthy": "#2e9e5b", "warning": "#f0a202", "critical": "#d64545"}
STATUS_ORDER = ["critical", "warning", "healthy"]
REQUIRED_COLUMNS = ["cycle", *FEATURE_COLS]


class ApiError(RuntimeError):
    """The API could not be reached or rejected a request; the message is safe to show."""


class ApiClient:
    """Thin HTTP client for the TurboRUL API."""

    def __init__(
        self, base_url: str | None = None, client: httpx.Client | None = None, timeout: float = 60
    ):
        self.base_url = (base_url or os.environ.get("TURBORUL_API_URL") or DEFAULT_API_URL).rstrip(
            "/"
        )
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def _call(self, method: str, path: str, **kwargs: Any) -> dict:
        try:
            resp = self._client.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            raise ApiError(
                f"Cannot reach the API at {self.base_url} ({type(exc).__name__}). "
                "Start it with `make serve`."
            ) from exc
        if resp.status_code >= 400:
            try:
                detail = resp.json()["detail"]
                if isinstance(detail, list):  # pydantic validation errors
                    detail = "; ".join(
                        f"{'.'.join(map(str, d['loc'][1:]))}: {d['msg']}" for d in detail[:3]
                    )
            except Exception:  # noqa: BLE001 - non-JSON error body
                detail = resp.text[:200]
            raise ApiError(f"API returned {resp.status_code}: {detail}")
        return resp.json()

    def health(self) -> dict:
        return self._call("GET", "/health")

    def model_info(self) -> dict:
        return self._call("GET", "/model")

    def predict(self, unit_id: Any, readings: pd.DataFrame) -> dict:
        body = {"unit_id": unit_id, "readings": _records(readings)}
        return self._call("POST", "/predict", json=body)

    def predict_batch(self, units: dict[Any, pd.DataFrame]) -> list[dict]:
        """Predict many engines, splitting into requests of at most MAX_BATCH units."""
        ids = list(units)
        out: list[dict] = []
        for i in range(0, len(ids), MAX_BATCH):
            chunk = [{"unit_id": u, "readings": _records(units[u])} for u in ids[i : i + MAX_BATCH]]
            out.extend(self._call("POST", "/predict/batch", json={"units": chunk})["predictions"])
        return out


def _records(df: pd.DataFrame) -> list[dict]:
    return df[REQUIRED_COLUMNS].astype({"cycle": int}).to_dict("records")


# ---------------------------------------------------------------- fleet / drill-down


def fleet_overview(
    client: ApiClient, test_raw: pd.DataFrame, true_rul: pd.Series | None, min_cycles: int
) -> pd.DataFrame:
    """One row per engine: predicted RUL and status from the API, most urgent first.

    Only each engine's last ``min_cycles`` cycles are sent: they are all the model can use, so the
    prediction is identical to sending the full history but the request is much smaller.
    """
    units = {
        int(u): g.sort_values("cycle").tail(min_cycles) for u, g in test_raw.groupby("unit_id")
    }
    preds = client.predict_batch(units)
    df = pd.DataFrame(preds).rename(columns={"unit_id": "engine"})
    df["cycles_observed"] = df["engine"].map(test_raw.groupby("unit_id")["cycle"].max())
    if true_rul is not None:
        df["true_rul (reference)"] = df["engine"].map(true_rul)
    df = df.drop(columns=["model_version", "n_cycles_received"])
    return df.sort_values("predicted_rul").reset_index(drop=True)


def rul_trajectory(client: ApiClient, engine_df: pd.DataFrame, min_cycles: int) -> pd.DataFrame:
    """Predicted RUL at every cycle >= ``min_cycles``, using only history up to that cycle."""
    g = engine_df.sort_values("cycle").reset_index(drop=True)
    units = {
        int(g.loc[i, "cycle"]): g.iloc[i - min_cycles + 1 : i + 1]
        for i in range(min_cycles - 1, len(g))
    }
    if not units:
        return pd.DataFrame(columns=["cycle", "predicted_rul", "status"])
    preds = client.predict_batch(units)
    df = pd.DataFrame(preds).rename(columns={"unit_id": "cycle"})
    return df[["cycle", "predicted_rul", "status"]].sort_values("cycle").reset_index(drop=True)


def true_rul_curve(engine_df: pd.DataFrame, true_rul_last: float, cap: int) -> pd.DataFrame:
    """True RUL at each cycle of a test engine (it loses one cycle of life per cycle)."""
    cycles = engine_df["cycle"].sort_values()
    raw = true_rul_last + (cycles.max() - cycles)
    return pd.DataFrame({"cycle": cycles.to_numpy(), "true_rul": raw.to_numpy(),
                         "true_rul_capped": raw.clip(upper=cap).to_numpy()})  # fmt: skip


# ---------------------------------------------------------------- upload


def parse_uploaded_csv(file: IO) -> dict[Any, pd.DataFrame]:
    """Read an uploaded CSV into ``{engine id: readings}``; raise ValueError with a clear message.

    Required columns: ``cycle`` + the 14 model sensors. If a ``unit_id`` column exists, each
    distinct id is one engine; otherwise the whole file is one engine. Extra columns are ignored.
    """
    try:
        df = pd.read_csv(file)
    except Exception as exc:  # noqa: BLE001 - any parse failure becomes a user message
        raise ValueError(f"Could not read the file as CSV: {exc}") from exc
    if df.empty:
        raise ValueError("The file has no rows.")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"The CSV needs a header with: {', '.join(REQUIRED_COLUMNS)}."
        )
    numeric = df[REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    bad = [c for c in REQUIRED_COLUMNS if numeric[c].isna().any()]
    if bad:
        raise ValueError(f"Non-numeric or empty values in column(s): {', '.join(bad)}.")
    df[REQUIRED_COLUMNS] = numeric
    if "unit_id" in df.columns:
        return {u: g.sort_values("cycle") for u, g in df.groupby("unit_id")}
    return {"uploaded engine": df.sort_values("cycle")}


def style_status(df: pd.DataFrame):
    """pandas Styler that colours the ``status`` column."""

    def colour(v: str) -> str:
        return f"background-color: {STATUS_COLORS.get(v, '#999')}; color: white; font-weight: 600"

    return df.style.map(colour, subset=["status"]).format({"predicted_rul": "{:.1f}"})
