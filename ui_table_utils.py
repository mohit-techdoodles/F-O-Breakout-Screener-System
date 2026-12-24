"""Shared UI table helpers for Streamlit DataFrames.

Ensures the first visible column (typically Symbol / Index / Sector) stays
pinned/frozen on the left edge while all remaining columns scroll horizontally.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

_SENTINEL = object()
_RANK_COL_NAMES = {"rank", "#", "sr", "sr.", "s.no", "sno"}
_ENTITY_COL_NAMES = {"symbol", "ticker", "stock", "sector", "index", "index name", "setup"}


def _supports_pinned_column() -> bool:
    """Return True if installed Streamlit ColumnConfig supports `pinned=True`."""
    try:
        return "pinned" in inspect.signature(st.column_config.Column).parameters
    except Exception:
        return False


def pin_first_column_config(
    data: Any,
    column_config: Optional[Dict[Any, Any]] = None,
    column_order: Optional[Iterable[Any]] = None,
) -> Optional[Dict[Any, Any]]:
    """Return a merged column_config with the first visible column pinned (`pinned=True`).

    Preserves all existing ColumnConfig settings (labels, formats, widths, help text)
    and respects explicit `pinned=False` or `None` (hidden column) overrides.
    """
    if data is None or not _supports_pinned_column():
        return column_config

    raw_df = getattr(data, "data", data)
    if isinstance(raw_df, pd.DataFrame):
        if isinstance(raw_df.columns, pd.MultiIndex):
            return column_config
        df_cols: List[Any] = list(raw_df.columns)
    elif isinstance(raw_df, dict) and raw_df:
        df_cols = list(raw_df.keys())
    else:
        return column_config

    if not df_cols:
        return column_config

    if column_order is not None:
        df_col_set = set(df_cols)
        ordered = [c for c in column_order if c in df_col_set]
    else:
        ordered = df_cols

    merged_cfg: Dict[Any, Any] = dict(column_config) if column_config else {}
    visible = [
        c for c in ordered
        if not (c in merged_cfg and merged_cfg[c] is None)
    ]
    if not visible:
        return column_config

    cols_to_pin: List[Any] = [visible[0]]
    if (
        len(visible) >= 2
        and str(visible[0]).strip().lower() in _RANK_COL_NAMES
        and str(visible[1]).strip().lower() in _ENTITY_COL_NAMES
    ):
        cols_to_pin.append(visible[1])

    for col in cols_to_pin:
        existing_entry = merged_cfg.get(col, _SENTINEL)
        if existing_entry is _SENTINEL:
            merged_cfg[col] = st.column_config.Column(pinned=True)
        elif isinstance(existing_entry, dict):
            entry_copy = dict(existing_entry)
            if entry_copy.get("pinned") is None:
                entry_copy["pinned"] = True
            merged_cfg[col] = entry_copy

    return merged_cfg


def install_sticky_first_column() -> None:
    """Wrap Streamlit's `dataframe` renderer once so every table pins its first column."""
    if not _supports_pinned_column():
        return

    current_cls_fn = DeltaGenerator.dataframe
    if getattr(current_cls_fn, "_sticky_first_col_wrapped", False):
        main_dg = getattr(st.dataframe, "__self__", None)
        if main_dg is not None and not getattr(st.dataframe, "_sticky_first_col_wrapped", False):
            st.dataframe = main_dg.dataframe
        return

    orig_cls_fn = current_cls_fn

    @functools.wraps(orig_cls_fn)
    def _sticky_dataframe(self: DeltaGenerator, *args: Any, **kwargs: Any) -> Any:
        data = args[0] if len(args) >= 1 else kwargs.get("data")
        existing_cfg = kwargs.get("column_config")
        column_order = kwargs.get("column_order")
        updated_cfg = pin_first_column_config(
            data,
            column_config=existing_cfg,
            column_order=column_order,
        )
        try:
            import ui_theme
            updated_cfg = ui_theme.build_clean_column_config(data, existing_config=updated_cfg)
        except Exception:
            pass
        if updated_cfg is not None:
            kwargs["column_config"] = updated_cfg
        return orig_cls_fn(self, *args, **kwargs)

    _sticky_dataframe._sticky_first_col_wrapped = True  # type: ignore[attr-defined]
    _sticky_dataframe._orig_dataframe = orig_cls_fn  # type: ignore[attr-defined]
    DeltaGenerator.dataframe = _sticky_dataframe  # type: ignore[method-assign]

    main_dg = getattr(st.dataframe, "__self__", None)
    if main_dg is not None:
        st.dataframe = main_dg.dataframe
