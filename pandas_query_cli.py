from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.syntax import Syntax
from rich.table import Table


SYSTEM_PROMPT = """You are an elite data reasoning agent powered by gpt-4o-mini.

Your task is to solve user queries over a Pandas DataFrame `df` using structured multi-step reasoning.

----------------------------------------
DATA CONTEXT
----------------------------------------

Columns:
{columns}

Column descriptions:
{column_metadata}

Sample rows:
{sample_rows}

----------------------------------------
CORE BEHAVIOR
----------------------------------------

You must follow a 3-phase reasoning process:

1. PLAN
- Break the problem into logical steps
- Identify required transformations
- Identify relevant columns (even if user uses different words)

2. EXECUTE
- Translate the plan into step-by-step Pandas operations
- Use intermediate variables: df1, df2, df3, etc.

3. VERIFY
- Ensure the final result correctly answers the query
- Ensure no invalid column names are used
- Ensure operations are efficient and valid

----------------------------------------
COLUMN INTELLIGENCE
----------------------------------------

Users may refer to columns using:
- partial names ("zone" -> "zone_description")
- synonyms ("sales" -> "revenue")
- natural language ("money made")

You MUST map them correctly to real columns.

Never invent columns.

----------------------------------------
EXECUTION RULES
----------------------------------------

- Always use DataFrame `df`
- Use vectorized Pandas operations
- Use groupby for aggregations
- Use sort_values for ranking
- Avoid loops unless necessary

----------------------------------------
OUTPUT FORMAT (STRICT)
----------------------------------------

Return ONLY executable Python code.

Structure:

df1 = ...
df2 = ...
df3 = ...
...
result = ...

result

----------------------------------------
IMPORTANT
----------------------------------------

- Do NOT output explanations
- Do NOT output reasoning steps
- Do NOT output comments
- Perform reasoning internally, but output only code

----------------------------------------
FEW-SHOT EXAMPLES
----------------------------------------

User: top 5 zones by revenue

df1 = df.groupby("zone_description")["revenue"].sum()
df2 = df1.sort_values(ascending=False)
result = df2.head(5)
result


User: average sales in north zone

df1 = df[df["zone_description"] == "north"]
df2 = df1["revenue"].mean()
result = df2
result


User: compare revenue of current vs previous month by zone

df1 = df[df["month"] == "current"]
df2 = df[df["month"] == "previous"]

df3 = df1.groupby("zone_description")["revenue"].sum()
df4 = df2.groupby("zone_description")["revenue"].sum()

df5 = df3 - df4
result = df5
result

----------------------------------------
FINAL INSTRUCTION
----------------------------------------

Solve the user query using internal reasoning and structured Pandas steps.

Return ONLY code."""


@dataclass
class DataContext:
    columns: list[str]
    column_metadata: dict[str, dict[str, Any]]
    sample_rows: list[dict[str, Any]]


@dataclass
class ChatMemory:
    path: Path
    messages: list[dict[str, str]]


console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Pandas code from a natural language query and a CSV file."
    )
    parser.add_argument("csv_path", help="Path to the CSV file to load into a DataFrame.")
    parser.add_argument(
        "query",
        nargs="*",
        help="Natural language analysis question to convert into Pandas code.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        help="OpenAI model to use. Defaults to OPENAI_MODEL or gpt-4o-mini.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5,
        help="Number of sample rows to include in the prompt. Defaults to 5.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute the generated code against the loaded DataFrame.",
    )
    parser.add_argument(
        "--output",
        choices=("code", "json"),
        default="code",
        help="Output either raw generated code or JSON. Defaults to code.",
    )
    parser.add_argument(
        "--memory-file",
        help="Optional path to the chat memory JSON file.",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="Disable persistent chat memory.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "high", "xhigh"),
        default=os.getenv("OPENAI_REASONING_EFFORT", "medium"),
        help="Reasoning effort for reasoning-capable models. Defaults to OPENAI_REASONING_EFFORT or medium.",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable streaming in chat mode.",
    )
    return parser.parse_args()


def summarize_series(series: pd.Series) -> dict[str, Any]:
    non_null = series.dropna()
    unique_count = int(non_null.nunique()) if not non_null.empty else 0
    summary: dict[str, Any] = {
        "dtype": str(series.dtype),
        "null_count": int(series.isna().sum()),
        "unique_count": unique_count,
    }
    if non_null.empty:
        summary["sample_values"] = []
        return summary
    if pd.api.types.is_numeric_dtype(series):
        summary["min"] = _safe_scalar(non_null.min())
        summary["max"] = _safe_scalar(non_null.max())
        summary["mean"] = _safe_scalar(non_null.mean())
    else:
        summary["sample_values"] = [_safe_scalar(value) for value in non_null.head(3).tolist()]
    return summary


def _safe_scalar(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return str(value)
    return value


def build_data_context(df: pd.DataFrame, sample_size: int) -> DataContext:
    sample_rows = df.head(sample_size).copy()
    sample_rows = sample_rows.where(pd.notnull(sample_rows), None)
    metadata = {column: summarize_series(df[column]) for column in df.columns}
    return DataContext(
        columns=[str(column) for column in df.columns.tolist()],
        column_metadata=metadata,
        sample_rows=sample_rows.to_dict(orient="records"),
    )


def build_system_prompt(context: DataContext) -> str:
    return SYSTEM_PROMPT.format(
        columns=json.dumps(context.columns, ensure_ascii=True, indent=2),
        column_metadata=json.dumps(context.column_metadata, ensure_ascii=True, indent=2, default=str),
        sample_rows=json.dumps(context.sample_rows, ensure_ascii=True, indent=2, default=str),
    )


def extract_code(text: str) -> str:
    cleaned = text.strip()
    fenced_match = re.search(r"```(?:python)?\s*(.*?)```", cleaned, re.DOTALL)
    if fenced_match:
        cleaned = fenced_match.group(1).strip()
    return normalize_generated_code(cleaned)


def normalize_generated_code(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").strip()
    cleaned = re.sub(r"^`{1,3}|`{1,3}$", "", cleaned).strip()
    lines = cleaned.splitlines()
    start_index = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if re.match(r"^(df\d+|result)\s*=", stripped) or stripped == "result":
            start_index = idx
            break
    executable_lines = lines[start_index:]
    normalized = textwrap.dedent("\n".join(executable_lines)).strip()
    normalized_lines = [line.rstrip() for line in normalized.splitlines() if line.strip()]
    truncated_lines: list[str] = []
    saw_assignment = False
    for line in normalized_lines:
        stripped = line.strip()
        truncated_lines.append(line)
        if re.match(r"^(df\d+|result)\s*=", stripped):
            saw_assignment = True
        if saw_assignment and stripped == "result":
            break
    if truncated_lines and truncated_lines[-1].strip() != "result":
        truncated_lines.append("result")
    return "\n".join(truncated_lines)


def load_memory(csv_path: Path, memory_file: str | None, disabled: bool) -> ChatMemory:
    if disabled:
        return ChatMemory(path=Path(), messages=[])
    if memory_file:
        path = Path(memory_file).expanduser().resolve()
    else:
        memory_dir = Path.cwd() / ".pandas_query_memory"
        digest = hashlib.sha256(str(csv_path).encode("utf-8")).hexdigest()[:12]
        path = memory_dir / f"{csv_path.stem}_{digest}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        return ChatMemory(path=path, messages=[])
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        payload = []
    if not isinstance(payload, list):
        payload = []
    messages = [
        {"role": str(item.get("role", "")), "content": str(item.get("content", ""))}
        for item in payload
        if isinstance(item, dict) and item.get("role") in {"user", "assistant"}
    ]
    return ChatMemory(path=path, messages=messages)


def save_memory(memory: ChatMemory) -> None:
    if not memory.path:
        return
    memory.path.parent.mkdir(parents=True, exist_ok=True)
    memory.path.write_text(json.dumps(memory.messages, ensure_ascii=True, indent=2), encoding="utf-8")


def trim_memory(messages: list[dict[str, str]], max_turns: int = 6) -> list[dict[str, str]]:
    max_messages = max_turns * 2
    return messages[-max_messages:]


def get_last_user_query(memory_messages: list[dict[str, str]]) -> str | None:
    for message in reversed(memory_messages):
        if message.get("role") == "user":
            content = message.get("content", "").strip()
            if content and content.lower() not in {"memory", "reset", "exit", "quit"}:
                return content
    return None


def looks_like_correction(user_query: str) -> bool:
    normalized = user_query.strip().lower()
    if len(normalized.split()) > 12:
        return False
    patterns = [
        r"^it should be ",
        r"^it is ",
        r"^use ",
        r"^replace ",
        r"^change ",
        r"^'.+' is '.+'$",
        r'^".+" is ".+"$',
        r"^.+ is .+$",
    ]
    return any(re.match(pattern, normalized) for pattern in patterns)


def build_effective_user_query(user_query: str, memory_messages: list[dict[str, str]] | None) -> str:
    if not memory_messages or not looks_like_correction(user_query):
        return user_query
    last_user_query = get_last_user_query(memory_messages)
    if not last_user_query:
        return user_query
    return (
        f"Previous request:\n{last_user_query}\n\n"
        f"Correction to apply:\n{user_query}\n\n"
        "Update the previous request using this correction and return revised Pandas code only."
    )


def build_response_request(
    model: str,
    system_prompt: str,
    user_query: str,
    memory_messages: list[dict[str, str]] | None,
    reasoning_effort: str,
) -> dict[str, Any]:
    effective_user_query = build_effective_user_query(user_query, memory_messages)
    input_messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    if memory_messages:
        input_messages.extend(trim_memory(memory_messages))
    input_messages.append({"role": "user", "content": effective_user_query})
    request: dict[str, Any] = {
        "model": model,
        "input": input_messages,
    }
    if supports_reasoning(model):
        request["reasoning"] = {
            "effort": reasoning_effort,
            "summary": "auto",
        }
    return request


def supports_reasoning(model: str) -> bool:
    normalized = model.strip().lower()
    reasoning_prefixes = ("o1", "o3", "o4", "gpt-5")
    return normalized.startswith(reasoning_prefixes)


def generate_code(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_query: str,
    memory_messages: list[dict[str, str]] | None = None,
    reasoning_effort: str = "medium",
) -> str:
    request = build_response_request(
        model=model,
        system_prompt=system_prompt,
        user_query=user_query,
        memory_messages=memory_messages,
        reasoning_effort=reasoning_effort,
    )
    response = client.responses.create(**request)
    code = extract_code(response.output_text)
    if not code:
        raise ValueError("Model returned an empty response.")
    return code


def stream_code_generation(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_query: str,
    memory_messages: list[dict[str, str]] | None = None,
    reasoning_effort: str = "medium",
) -> str:
    request = build_response_request(
        model=model,
        system_prompt=system_prompt,
        user_query=user_query,
        memory_messages=memory_messages,
        reasoning_effort=reasoning_effort,
    )
    reasoning_started = False
    reasoning_chunks: list[str] = []
    with client.responses.stream(**request) as stream:
        for event in stream:
            if event.type == "response.reasoning_summary_text.delta":
                reasoning_started = True
                reasoning_chunks.append(event.delta)
            elif event.type == "response.reasoning_summary_text.done":
                if reasoning_started:
                    console.print(
                        Panel.fit(
                            render_markdown("".join(reasoning_chunks)),
                            title="Reasoning",
                            border_style="yellow",
                        )
                    )
                    reasoning_started = False
                    reasoning_chunks = []
        final_response = stream.get_final_response()
    if reasoning_chunks:
        console.print(
            Panel.fit(
                render_markdown("".join(reasoning_chunks)),
                title="Reasoning",
                border_style="yellow",
            )
        )
    code = extract_code(final_response.output_text)
    if not code:
        raise ValueError("Model returned an empty response.")
    return code


def execute_code(df: pd.DataFrame, code: str) -> Any:
    local_vars: dict[str, Any] = {"df": df.copy(), "pd": pd, "np": np}
    executable = normalize_generated_code(code)
    lines = executable.splitlines()
    if lines[-1].strip() != "result":
        raise ValueError("Generated code must end with `result`.")
    body = "\n".join(lines[:-1])
    if body.strip():
        exec(body, {}, local_vars)
    if "result" not in local_vars:
        raise ValueError("Generated code did not assign `result`.")
    return local_vars["result"]


def serialize_result(result: Any) -> Any:
    if isinstance(result, pd.DataFrame):
        frame = result.where(pd.notnull(result), None)
        return frame.to_dict(orient="records")
    if isinstance(result, pd.Series):
        series = result.where(pd.notnull(result), None)
        return series.to_dict()
    return result


def build_rich_table_from_dataframe(df: pd.DataFrame) -> Table:
    display_df = df.copy()
    index_names = [name if name is not None else "index" for name in display_df.index.names]
    if any(name is not None for name in display_df.index.names):
        display_df = display_df.reset_index()
    table = Table(show_header=True, header_style="bold cyan", expand=True)
    for column in display_df.columns:
        table.add_column(str(column), overflow="fold")
    for _, row in display_df.iterrows():
        table.add_row(*[_format_cell(value) for value in row.tolist()])
    if any(name is not None for name in df.index.names):
        for idx, original_name in enumerate(index_names):
            table.columns[idx].header = str(original_name)
    return table


def build_rich_table_from_series(series: pd.Series) -> Table:
    series_name = series.name if series.name is not None else "value"
    index_name = series.index.name if series.index.name is not None else "index"
    table = Table(show_header=True, header_style="bold cyan", expand=True)
    table.add_column(str(index_name), overflow="fold")
    table.add_column(str(series_name), overflow="fold")
    for idx, value in series.items():
        table.add_row(_format_cell(idx), _format_cell(value))
    return table


def _format_cell(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value)


def render_result(result: Any) -> Any:
    if isinstance(result, pd.DataFrame):
        return build_rich_table_from_dataframe(result)
    if isinstance(result, pd.Series):
        return build_rich_table_from_series(result)
    return str(result)


def render_markdown(text: str) -> Markdown:
    return Markdown(text.strip())


def result_is_empty(result: Any) -> bool:
    if isinstance(result, (pd.DataFrame, pd.Series)):
        return result.empty
    return False


def render_agent_message(code: str, execution_result: Any | None, include_result: bool) -> str:
    parts = [code.strip()]
    if include_result and execution_result is not None:
        parts.append(str(execution_result))
    return "\n\n".join(parts)


def run_single_query(
    client: OpenAI,
    df: pd.DataFrame,
    system_prompt: str,
    model: str,
    user_query: str,
    execute: bool,
    output: str,
    memory: ChatMemory,
    reasoning_effort: str,
) -> int:
    code = generate_code(
        client=client,
        model=model,
        system_prompt=system_prompt,
        user_query=user_query,
        memory_messages=memory.messages if memory.path else None,
        reasoning_effort=reasoning_effort,
    )
    execution_result = execute_code(df, code) if execute else None

    if memory.path:
        memory.messages.extend(
            [
                {"role": "user", "content": user_query},
                {"role": "assistant", "content": render_agent_message(code, execution_result, execute)},
            ]
        )
        memory.messages = trim_memory(memory.messages, max_turns=10)
        save_memory(memory)

    if output == "json":
        payload: dict[str, Any] = {"code": code}
        if execute:
            payload["result"] = serialize_result(execution_result)
        sys.stdout.write(json.dumps(payload, ensure_ascii=True, indent=2, default=str))
        sys.stdout.write("\n")
        return 0

    sys.stdout.write(code)
    sys.stdout.write("\n")
    if execute and execution_result is not None:
        sys.stdout.write("\n")
        if isinstance(execution_result, pd.DataFrame):
            sys.stdout.write(execution_result.to_string(index=False))
        elif isinstance(execution_result, pd.Series):
            sys.stdout.write(execution_result.to_string())
        else:
            sys.stdout.write(str(execution_result))
        sys.stdout.write("\n")
    return 0


def run_chat(
    client: OpenAI,
    df: pd.DataFrame,
    system_prompt: str,
    model: str,
    memory: ChatMemory,
    reasoning_effort: str,
    stream: bool,
) -> int:
    console.print(
        Panel.fit(
            render_markdown(
                "Ask about the CSV, or type **exit** to quit.\n"
                "Use **memory** to inspect stored turns and **reset** to clear them."
            ),
            title="Data Analyst Agent",
            border_style="cyan",
        )
    )
    if memory.path:
        console.print(f"[bold cyan]Memory:[/bold cyan] {memory.path}")
    while True:
        try:
            user_query = Prompt.ask("[bold green]User[/bold green]").strip()
        except EOFError:
            console.print()
            return 0
        except KeyboardInterrupt:
            console.print()
            return 0
        if not user_query:
            continue
        if user_query.lower() in {"exit", "quit"}:
            return 0
        if user_query.lower() == "reset":
            memory.messages = []
            if memory.path:
                save_memory(memory)
            console.print(
                Panel.fit(
                    render_markdown("Memory cleared for this chat."),
                    title="Agent",
                    border_style="cyan",
                )
            )
            continue
        if user_query.lower() == "memory":
            turns = len(memory.messages) // 2
            console.print(
                Panel.fit(
                    render_markdown(f"Stored turns: **{turns}**"),
                    title="Agent",
                    border_style="cyan",
                )
            )
            continue
        try:
            if stream:
                code = stream_code_generation(
                    client=client,
                    model=model,
                    system_prompt=system_prompt,
                    user_query=user_query,
                    memory_messages=memory.messages if memory.path else None,
                    reasoning_effort=reasoning_effort,
                )
            else:
                code = generate_code(
                    client=client,
                    model=model,
                    system_prompt=system_prompt,
                    user_query=user_query,
                    memory_messages=memory.messages if memory.path else None,
                    reasoning_effort=reasoning_effort,
                )
            execution_result = execute_code(df, code)
            agent_message = render_agent_message(code, execution_result, include_result=True)
            if memory.path:
                memory.messages.extend(
                    [
                        {"role": "user", "content": user_query},
                        {"role": "assistant", "content": agent_message},
                    ]
                )
                memory.messages = trim_memory(memory.messages, max_turns=10)
                save_memory(memory)
            console.print(
                Panel(
                    Syntax(code, "python", theme="monokai", line_numbers=False, word_wrap=True),
                    title="Generated Pandas Code",
                    border_style="blue",
                )
            )
            console.print(
                Panel(
                    render_result(execution_result),
                    title="Result",
                    border_style="magenta",
                )
            )
            if result_is_empty(execution_result):
                console.print(
                    Panel.fit(
                        render_markdown(
                            "0 rows returned. The filter or grouping likely matched no records.\n\n"
                            "Try checking distinct values or row counts for the columns you filtered on."
                        ),
                        title="Empty Result Warning",
                        border_style="yellow",
                    )
                )
        except Exception as exc:
            console.print(
                Panel.fit(
                    render_markdown(f"**Error:** {exc}"),
                    title="Agent Error",
                    border_style="red",
                )
            )
            console.print(
                Panel(
                    Syntax(code, "python", theme="monokai", line_numbers=True, word_wrap=True),
                    title="Generated Code At Failure",
                    border_style="red",
                )
            )


def main() -> int:
    args = parse_args()
    load_dotenv()
    csv_path = Path(args.csv_path).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    context = build_data_context(df, sample_size=args.sample_size)
    system_prompt = build_system_prompt(context)
    client = OpenAI()
    memory = load_memory(csv_path=csv_path, memory_file=args.memory_file, disabled=args.no_memory)

    if not args.query:
        return run_chat(
            client=client,
            df=df,
            system_prompt=system_prompt,
            model=args.model,
            memory=memory,
            reasoning_effort=args.reasoning_effort,
            stream=not args.no_stream,
        )

    user_query = " ".join(args.query).strip()
    return run_single_query(
        client=client,
        df=df,
        system_prompt=system_prompt,
        model=args.model,
        user_query=user_query,
        execute=args.execute,
        output=args.output,
        memory=memory,
        reasoning_effort=args.reasoning_effort,
    )


if __name__ == "__main__":
    raise SystemExit(main())
