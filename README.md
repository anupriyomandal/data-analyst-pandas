# Pandas Query CLI

Small CLI tool that loads a CSV into `df`, sends dataframe context plus your natural-language question to OpenAI, and returns step-by-step Pandas code with the final value stored in `result`.

The interactive mode uses `rich` for a cleaner chatbot-style terminal UI.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
printf "OPENAI_API_KEY=your_key_here\n" > .env
```

## Usage

Start chatbot mode:

```bash
python /Users/anupriyomandal/Documents/AI/data-analyst-agent/pandas_query_cli.py /path/to/data.csv
```

Inside chat mode:

- Type your question after `User:`
- Type `memory` to see how many turns are stored
- Type `reset` to clear remembered context
- Type `exit` or `quit` to leave

One-shot generate code:

```bash
python /Users/anupriyomandal/Documents/AI/data-analyst-agent/pandas_query_cli.py /path/to/data.csv top 5 products by revenue
```

Generate code and execute it locally:

```bash
python /Users/anupriyomandal/Documents/AI/data-analyst-agent/pandas_query_cli.py /path/to/data.csv top 5 products by revenue --execute
```

Return JSON:

```bash
python /Users/anupriyomandal/Documents/AI/data-analyst-agent/pandas_query_cli.py /path/to/data.csv average sales in north zone --output json
```

## Notes

- The query is passed as plain command-line arguments, so you can quote it as a single string if you prefer.
- The CLI includes column names, lightweight column metadata, and sample rows in the prompt.
- `--execute` runs the generated code against a local copy of the dataframe and prints the resulting value after the code.
- Chat mode automatically executes each generated query and prints both the code and the result.
- The default model is `gpt-5.2`, and you can override it with `--model` or `OPENAI_MODEL`.
- The CLI automatically loads environment variables from `.env` in the current working directory.
- Chat memory is stored in `/Users/anupriyomandal/Documents/AI/data-analyst-agent/.pandas_query_memory/` by default and is tied to the CSV path.
- Use `--no-memory` to disable persistent memory or `--memory-file /path/to/file.json` to choose your own memory file.
