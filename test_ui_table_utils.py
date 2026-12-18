"""Unit tests for sticky first-column table pinning across Streamlit DataFrames."""

import inspect
import unittest

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

import ui_table_utils as utu


class UiTableUtilsTests(unittest.TestCase):
    def test_pin_first_column_config_variants(self):
        df = pd.DataFrame([{"Symbol": "RELIANCE", "LTP": 2950.0, "Chg%": 1.2}])

        # 1. No existing column_config -> pins Symbol
        cfg1 = utu.pin_first_column_config(df)
        self.assertIsNotNone(cfg1)
        self.assertTrue(cfg1["Symbol"]["pinned"])

        # 2. Preserves existing TextColumn metadata & pins Symbol
        existing = {
            "Symbol": st.column_config.TextColumn("Symbol", width="small", help="Ticker"),
            "LTP": st.column_config.NumberColumn("LTP", format="%.2f"),
        }
        cfg2 = utu.pin_first_column_config(df, column_config=existing)
        self.assertTrue(cfg2["Symbol"]["pinned"])
        self.assertEqual(cfg2["Symbol"]["width"], "small")
        self.assertEqual(cfg2["Symbol"]["help"], "Ticker")
        self.assertIsNone(cfg2["LTP"]["pinned"])

        # 3. Respects explicit pinned=False override
        explicit_unpinned = {"Symbol": st.column_config.TextColumn("Symbol", pinned=False)}
        cfg3 = utu.pin_first_column_config(df, column_config=explicit_unpinned)
        self.assertFalse(cfg3["Symbol"]["pinned"])

        # 4. Styler + column_order + Rank/Sector table
        rank_df = pd.DataFrame([{"rank": 1, "sector": "Nifty IT", "rs_ratio": 1.05}])
        styler = rank_df.style.format({"rs_ratio": "{:.2f}"})
        cfg4 = utu.pin_first_column_config(styler)
        self.assertTrue(cfg4["rank"]["pinned"])
        self.assertTrue(cfg4["sector"]["pinned"])

        # 5. Hidden first column via None -> pins next visible column
        cfg5 = utu.pin_first_column_config(df, column_config={"Symbol": None})
        self.assertIsNone(cfg5["Symbol"])
        self.assertTrue(cfg5["LTP"]["pinned"])

        # 6. Empty DataFrame -> unchanged
        self.assertIsNone(utu.pin_first_column_config(pd.DataFrame()))

    def test_install_sticky_first_column_preserves_signature_and_pins_in_apptest(self):
        script = """
import inspect
import pandas as pd
import streamlit as st
from ui_table_utils import install_sticky_first_column

install_sticky_first_column()
install_sticky_first_column()  # idempotent

# Signature preserved for helpers like app.get_width_kw(st.dataframe)
assert "use_container_width" in inspect.signature(st.dataframe).parameters

df = pd.DataFrame([{"Symbol": "INFY", "LTP": 1800.0, "RVOL": 1.8}])
st.dataframe(df, hide_index=True)

styler = df.style.format({"LTP": "{:.2f}"})
st.dataframe(styler, column_config={"Symbol": st.column_config.TextColumn("Symbol", width="small")})
"""
        at = AppTest.from_string(script).run()
        self.assertEqual([e.message for e in at.exception], [])
        self.assertEqual(len(at.dataframe), 2)
        self.assertIn('"pinned": true', at.dataframe[0].proto.columns)
        self.assertIn('"pinned": true', at.dataframe[1].proto.columns)
        self.assertIn("use_container_width", inspect.signature(st.dataframe).parameters)


if __name__ == "__main__":
    unittest.main()
