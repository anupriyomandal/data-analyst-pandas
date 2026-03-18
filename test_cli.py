import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from pandas_query_cli import (
    build_response_request,
    build_rich_table_from_dataframe,
    build_rich_table_from_series,
    build_effective_user_query,
    build_data_context,
    build_system_prompt,
    execute_code,
    extract_code,
    load_memory,
    normalize_generated_code,
    result_is_empty,
    save_memory,
)


class PandasQueryCliTests(unittest.TestCase):
    def test_extract_code_from_fence(self) -> None:
        text = "```python\ndf1 = df.head(1)\nresult = df1\nresult\n```"
        self.assertEqual(extract_code(text), "df1 = df.head(1)\nresult = df1\nresult")

    def test_normalize_generated_code_removes_prose_and_indent(self) -> None:
        text = "Here is the code:\n\n    df1 = df.copy()\n    result = df1\n    result"
        self.assertEqual(normalize_generated_code(text), "df1 = df.copy()\nresult = df1\nresult")

    def test_normalize_generated_code_strips_embedded_dataframe_output(self) -> None:
        text = (
            "df1 = df.copy()\n"
            "result = df1\n"
            "result\n"
            "   col1  col2\n"
            "0     a     1\n"
            "result"
        )
        self.assertEqual(normalize_generated_code(text), "df1 = df.copy()\nresult = df1\nresult")

    def test_build_prompt_includes_columns(self) -> None:
        df = pd.DataFrame({"sales": [10, 20], "zone_description": ["north", "south"]})
        context = build_data_context(df, sample_size=2)
        prompt = build_system_prompt(context)
        self.assertIn('"sales"', prompt)
        self.assertIn('"zone_description"', prompt)

    def test_execute_code_returns_scalar(self) -> None:
        df = pd.DataFrame({"sales": [10, 20]})
        result = execute_code(df, 'df1 = df["sales"].sum()\nresult = df1\nresult')
        self.assertEqual(result, 30)

    def test_execute_code_supports_numpy_alias(self) -> None:
        df = pd.DataFrame({"sales": [10, 20]})
        result = execute_code(df, 'df1 = np.divide(df["sales"].sum(), 2)\nresult = df1\nresult')
        self.assertEqual(result, 15)

    def test_execute_code_returns_dataframe(self) -> None:
        df = pd.DataFrame({"sales": [10, 20], "zone": ["north", "south"]})
        result = execute_code(df, 'df1 = df[["zone", "sales"]]\nresult = df1\nresult')
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(list(result.columns), ["zone", "sales"])

    def test_build_rich_table_from_dataframe_uses_columns(self) -> None:
        df = pd.DataFrame({"zone": ["north"], "sales": [10]})
        table = build_rich_table_from_dataframe(df)
        self.assertEqual([column.header for column in table.columns], ["zone", "sales"])

    def test_build_rich_table_from_series_uses_index_and_name(self) -> None:
        series = pd.Series([10], index=["north"], name="sales")
        table = build_rich_table_from_series(series)
        self.assertEqual([column.header for column in table.columns], ["index", "sales"])

    def test_build_effective_user_query_merges_correction(self) -> None:
        query = build_effective_user_query(
            "'Zone' is 'Zone Description'",
            [{"role": "user", "content": "top 5 zones by invoice qty for category 2120 to 2129"}],
        )
        self.assertIn("Previous request", query)
        self.assertIn("Correction to apply", query)

    def test_build_response_request_includes_reasoning(self) -> None:
        request = build_response_request(
            model="gpt-5.4",
            system_prompt="system",
            user_query="top 5 zones",
            memory_messages=None,
            reasoning_effort="high",
        )
        self.assertEqual(request["reasoning"]["effort"], "high")
        self.assertEqual(request["reasoning"]["summary"], "auto")
        self.assertEqual(request["input"][-1]["content"], "top 5 zones")

    def test_build_response_request_skips_reasoning_for_gpt_4o_mini(self) -> None:
        request = build_response_request(
            model="gpt-4o-mini",
            system_prompt="system",
            user_query="top 5 zones",
            memory_messages=None,
            reasoning_effort="high",
        )
        self.assertNotIn("reasoning", request)

    def test_result_is_empty_detects_empty_dataframe(self) -> None:
        self.assertTrue(result_is_empty(pd.DataFrame(columns=["zone", "sales"])))
        self.assertTrue(result_is_empty(pd.Series(dtype="float64")))
        self.assertFalse(result_is_empty(pd.DataFrame({"zone": ["north"]})))

    def test_memory_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sales.csv"
            csv_path.write_text("sales\n10\n", encoding="utf-8")
            memory_path = Path(tmpdir) / "memory.json"
            memory = load_memory(csv_path=csv_path, memory_file=str(memory_path), disabled=False)
            memory.messages.append({"role": "user", "content": "top sales"})
            save_memory(memory)
            reloaded = load_memory(csv_path=csv_path, memory_file=str(memory_path), disabled=False)
            self.assertEqual(reloaded.messages, [{"role": "user", "content": "top sales"}])


if __name__ == "__main__":
    unittest.main()
