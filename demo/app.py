# Copyright (c) Alibaba Cloud.
#
# This demo is adapted from the official Qwen Gradio web demo and redesigned
# as a data-analysis agent interface for STA323 Project 2 Q1(4).

"""Local Qwen data-agent web demo based on Gradio."""

from argparse import ArgumentParser
from pathlib import Path
from threading import Thread
import gc
import io
import json
import re
import sqlite3
import textwrap
import traceback
from contextlib import redirect_stdout

import gradio as gr
import pandas as pd
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    TextIteratorStreamer,
)


# DEFAULT_CKPT_PATH = "Qwen/Qwen3-0.6B"
DEFAULT_CKPT_PATH = "Qwen/Qwen3.5-0.8B"
OFFICIAL_QWEN35_CKPT_PATH = "Qwen/Qwen3.5-0.8B"
SUPPORTED_FILES = ".csv, .tsv, .xlsx, .xls, .json, .jsonl, .parquet, .sqlite, .db"
MAX_TOOL_RETRIES = 2
PROMPT_PRESETS = [
    {
        "label": "Summarize",
        "text": "Summarize this dataset in one screen: schema, missing values, and obvious quality issues.",
    },
    {
        "label": "Predictors",
        "text": "Tell me which columns are useful for prediction and which should be dropped.",
    },
    {
        "label": "Analysis plan",
        "text": "Write a compact pandas plan to analyze the main drivers of the target column.",
    },
    {
        "label": "Generate code",
        "text": "Generate Python code for a clean exploratory analysis and one useful chart.",
    },
]


APP_CSS = """
:root {
    --bg: #f6f8fb;
    --panel: #ffffff;
    --panel-soft: #f8fafc;
    --line: #e5e7eb;
    --ink: #0f172a;
    --muted: #64748b;
    --accent: #2563eb;
    --accent-strong: #1d4ed8;
    --accent-soft: #dbeafe;
    --teal: #0f766e;
    --shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
    --radius: 12px;
}

* {
    box-sizing: border-box;
}

.gradio-container {
    background: var(--bg);
    min-height: 100vh;
    padding: 16px !important;
    font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: var(--ink);
    letter-spacing: 0;
}

.app-shell {
    max-width: 1520px;
    margin: 0 auto;
    gap: 16px;
}

.topbar {
    position: sticky;
    top: 0;
    z-index: 10;
    background: rgba(246, 248, 251, 0.9);
    backdrop-filter: blur(14px);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 14px 16px;
}

.topbar-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
}

.brand-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
}

.brand-mark {
    width: 40px;
    height: 40px;
    border-radius: 11px;
    display: grid;
    place-items: center;
    background: linear-gradient(135deg, var(--accent) 0%, var(--teal) 100%);
    color: #fff;
    font-weight: 800;
    font-size: 15px;
    letter-spacing: 0;
    box-shadow: 0 8px 18px rgba(37, 99, 235, 0.24);
}

.brand-copy h1 {
    margin: 0;
    font-size: 18px;
    line-height: 1.15;
    font-weight: 760;
}

.brand-copy p {
    margin: 3px 0 0;
    color: var(--muted);
    font-size: 12px;
    line-height: 1.4;
}

.topbar-actions {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}

.pill {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 7px 10px;
    border: 1px solid var(--line);
    border-radius: 999px;
    background: var(--panel);
    color: var(--muted);
    font-size: 12px;
    white-space: nowrap;
}

.pill strong {
    color: var(--ink);
    font-weight: 700;
}

.workspace-grid {
    display: grid;
    grid-template-columns: 290px minmax(0, 1fr) 360px;
    gap: 16px;
    align-items: start;
    margin-top: 16px;
}

.panel {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 16px;
}

.panel-title {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin: 0 0 12px;
    color: var(--ink);
    font-size: 13px;
    font-weight: 760;
}

.panel-subtitle {
    color: var(--muted);
    font-size: 12px;
    line-height: 1.45;
    margin-top: -4px;
    margin-bottom: 12px;
}

.stack {
    display: flex;
    flex-direction: column;
    gap: 12px;
}

.mini-card {
    border: 1px solid var(--line);
    background: var(--panel-soft);
    border-radius: 10px;
    padding: 12px;
}

.mini-card h3 {
    margin: 0;
    font-size: 13px;
    font-weight: 700;
}

.mini-card p {
    margin: 6px 0 0;
    color: var(--muted);
    font-size: 12px;
    line-height: 1.45;
}

.workspace-tag {
    display: inline-flex;
    align-items: center;
    padding: 4px 8px;
    border-radius: 999px;
    font-size: 11px;
    color: var(--teal);
    background: rgba(15, 118, 110, 0.08);
    margin-bottom: 8px;
}

.status-list {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}

.status-chip {
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 6px 9px;
    background: #fff;
    color: var(--muted);
    font-size: 11px;
}

.status-chip strong {
    color: var(--ink);
    font-weight: 700;
}

.chat-frame {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    overflow: hidden;
    padding: 14px;
}

.chat-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding-bottom: 10px;
    margin-bottom: 10px;
    border-bottom: 1px solid var(--line);
}

.chat-head h2 {
    margin: 0;
    font-size: 14px;
    font-weight: 760;
}

.chat-head p {
    margin: 3px 0 0;
    color: var(--muted);
    font-size: 12px;
}

.data-agent-chat {
    min-height: 560px;
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 14px;
}

.data-agent-chat .message {
    border-radius: 14px !important;
}

.data-agent-chat .user {
    background: #eff6ff !important;
    color: #0f172a !important;
}

.data-agent-chat .assistant {
    background: #f8fafc !important;
    color: #0f172a !important;
}

.composer-row {
    margin-top: 10px;
    gap: 10px;
}

.primary-btn, .secondary-btn, .chip-btn {
    border-radius: 10px !important;
    font-weight: 650 !important;
    border: 1px solid var(--line) !important;
    box-shadow: none !important;
}

.primary-btn {
    background: var(--accent) !important;
    color: white !important;
    border-color: var(--accent) !important;
}

.secondary-btn, .chip-btn {
    background: #fff !important;
    color: var(--ink) !important;
}

.primary-btn:hover {
    background: var(--accent-strong) !important;
    color: white !important;
}

.secondary-btn:hover, .chip-btn:hover {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}

.chip-strip {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
    margin-top: 10px;
}

.gr-file {
    border: 1px dashed var(--line) !important;
    background: var(--panel-soft) !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

.gr-textbox textarea, .gr-textbox input {
    border-radius: 12px !important;
    border: 1px solid var(--line) !important;
    background: #fff !important;
    color: var(--ink) !important;
}

.gr-textbox textarea:focus, .gr-textbox input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
}

.gr-dataframe, .gr-code {
    border-radius: 12px !important;
    border: 1px solid var(--line) !important;
}

.output-tabs {
    background: var(--panel);
    border-radius: var(--radius);
    border: 1px solid var(--line);
    box-shadow: var(--shadow);
    padding: 12px;
}

.footer-note {
    color: var(--muted);
    font-size: 12px;
    line-height: 1.55;
    margin-top: 8px;
}

.compact-note {
    color: var(--muted);
    font-size: 12px;
    line-height: 1.5;
}

.muted-surface {
    background: var(--panel-soft);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 12px;
}

.topbar-actions .gr-button {
    min-width: 0 !important;
}

.right-rail {
    display: flex;
    flex-direction: column;
    gap: 12px;
}

.hidden-label .label {
    display: none !important;
}

@media (max-width: 1180px) {
    .workspace-grid {
        grid-template-columns: 1fr;
    }
}

@media (max-width: 860px) {
    .topbar-row {
        flex-direction: column;
        align-items: flex-start;
    }

    .chip-strip {
        grid-template-columns: 1fr;
    }
}
"""


SYSTEM_PROMPT = """You are Data Agent, a careful data-analysis assistant.
The user may upload a dataset and ask questions in natural language.

Act like a pragmatic analyst:
1. Identify the analysis goal.
2. Use the dataset profile when available.
3. If the task requires calculation, output executable Python code in one fenced ```python block.
4. Use pandas for tabular files and sqlite3 for SQLite databases.
5. Keep final answers concise and concrete.
"""


PLANNER_PROMPT = """You are the planning part of a data-analysis agent.

Given the user question and the uploaded dataset profile, write exactly one executable
Python code block that computes the answer. The code runs locally in a restricted
workspace.

Rules:
- Use the variable DATA_PATH for the uploaded file path.
- Use pandas for csv/tsv/xlsx/json/jsonl/parquet files.
- Use sqlite3 and pandas.read_sql_query for sqlite/db files.
- Print useful intermediate facts and the final result.
- If you create a chart, save it to CHART_PATH.
- Do not use network access, shell commands, input(), or file deletion.
- Do not explain outside the code block.
"""


FINALIZER_PROMPT = """You are the final response part of a data-analysis agent.

Use the user question, dataset profile, generated code, and execution output to write a
concise final answer. Mention important assumptions and data-quality caveats. If the
code failed, explain the likely issue and provide a corrected high-level plan.
"""


GENERAL_CHAT_PROMPT = """You are Qwen Data Agent running locally on the user's laptop.
No dataset is uploaded yet, so answer as a normal assistant.

Rules:
- Answer naturally and briefly.
- Do not claim to inspect data unless a dataset has been uploaded.
- Do not generate Python or SQL unless the user asks for code.
- Do not output <think> tags or hidden reasoning.
- If the user asks about data analysis, mention that they can upload a dataset to switch into agent mode.
"""


def _get_args():
    parser = ArgumentParser(description="Qwen data-agent web demo.")
    parser.add_argument(
        "-c",
        "--checkpoint-path",
        type=str,
        default=DEFAULT_CKPT_PATH,
        help="Checkpoint name or local path. Default: %(default)r",
    )
    parser.add_argument("--cpu-only", action="store_true", help="Run demo with CPU only.")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Launch only the frontend with a mock response instead of loading a model.",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "image-text", "causal-lm"],
        default="auto",
        help=(
            "Model backend. Default auto uses causal-lm for Qwen/Qwen3-0.6B; "
            "use image-text for Qwen/Qwen3.5-0.8B when your Transformers version supports it."
        ),
    )
    parser.add_argument(
        "--share",
        action="store_true",
        default=False,
        help="Create a publicly shareable link for the interface.",
    )
    parser.add_argument(
        "--inbrowser",
        action="store_true",
        default=False,
        help="Automatically launch the interface in a browser tab.",
    )
    parser.add_argument("--server-port", type=int, default=8000, help="Demo server port.")
    parser.add_argument("--server-name", type=str, default="127.0.0.1", help="Demo server name.")
    return parser.parse_args()


def _load_model_tokenizer(args):
    if args.mock:
        return None, None

    device_map = "cpu" if args.cpu_only else "auto"

    use_image_text = args.backend == "image-text" or (
        args.backend == "auto" and "qwen3.5" in args.checkpoint_path.lower()
    )
    if use_image_text:
        processor = AutoProcessor.from_pretrained(
            args.checkpoint_path,
            trust_remote_code=True,
            resume_download=True,
        )
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                args.checkpoint_path,
                torch_dtype="auto",
                device_map=device_map,
                trust_remote_code=True,
            ).eval()
        except ValueError as exc:
            message = str(exc)
            if "qwen3_5" in message:
                raise RuntimeError(
                    "Your installed Transformers does not recognize the Qwen3.5 architecture. "
                    "For local demo reliability, run the default Qwen/Qwen3-0.6B model, or upgrade "
                    "Transformers from source before using Qwen/Qwen3.5-0.8B."
                ) from exc
            raise
        model.generation_config.max_new_tokens = 2048
        return model, processor

    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint_path,
        trust_remote_code=True,
        resume_download=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint_path,
        torch_dtype="auto",
        device_map=device_map,
        trust_remote_code=True,
    ).eval()
    model.generation_config.max_new_tokens = 2048
    return model, tokenizer


def _to_path(file_obj):
    if file_obj is None:
        return None
    if isinstance(file_obj, str):
        return Path(file_obj)
    if isinstance(file_obj, dict) and "path" in file_obj:
        return Path(file_obj["path"])
    name = getattr(file_obj, "name", None)
    return Path(name) if name else None


def _read_table(path):
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path), None
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t"), None
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path), None
    if suffix == ".json":
        return pd.read_json(path), None
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True), None
    if suffix == ".parquet":
        return pd.read_parquet(path), None
    if suffix in {".sqlite", ".db"}:
        with sqlite3.connect(path) as conn:
            tables = pd.read_sql_query(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name", conn
            )["name"].tolist()
            if not tables:
                raise ValueError("No table was found in this SQLite database.")
            table_name = tables[0]
            df = pd.read_sql_query(f'SELECT * FROM "{table_name}" LIMIT 200', conn)
            return df, {"sqlite_tables": tables, "preview_table": table_name}
    raise ValueError(f"Unsupported file type: {suffix or 'unknown'}")


def _build_profile_markdown(path, df, extra=None):
    extra = extra or {}
    missing = df.isna().sum()
    missing_top = missing[missing > 0].sort_values(ascending=False).head(8)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    text_cols = df.select_dtypes(include="object").columns.tolist()

    lines = [
        f"**File:** `{path.name}`",
        f"**Shape:** {len(df):,} rows x {len(df.columns):,} columns",
        f"**Numeric columns:** {len(numeric_cols)}",
        f"**Text/categorical columns:** {len(text_cols)}",
    ]

    if extra.get("sqlite_tables"):
        tables = ", ".join(extra["sqlite_tables"][:8])
        lines.append(f"**SQLite tables:** {tables}")
        lines.append(f"**Preview table:** `{extra['preview_table']}`")

    if missing_top.empty:
        lines.append("**Missing values:** no missing values detected in preview.")
    else:
        missing_text = ", ".join(f"`{col}`={int(val)}" for col, val in missing_top.items())
        lines.append(f"**Top missing columns:** {missing_text}")

    columns = ", ".join(f"`{col}`" for col in df.columns[:16])
    if len(df.columns) > 16:
        columns += ", ..."
    lines.append(f"**Columns:** {columns}")
    return "\n\n".join(lines)


def _decode_data_context(data_context):
    if not data_context:
        return {}
    try:
        return json.loads(data_context)
    except json.JSONDecodeError:
        return {}


def _starter_code(path, df):
    suffix = path.suffix.lower()
    if suffix in {".sqlite", ".db"}:
        return textwrap.dedent(
            f"""\
            import sqlite3
            import pandas as pd

            db_path = r"{path}"
            with sqlite3.connect(db_path) as conn:
                tables = pd.read_sql_query(
                    "SELECT name FROM sqlite_master WHERE type='table'",
                    conn,
                )
                print(tables)
            """
        )

    reader = {
        ".csv": "pd.read_csv",
        ".tsv": "lambda p: pd.read_csv(p, sep='\\t')",
        ".xlsx": "pd.read_excel",
        ".xls": "pd.read_excel",
        ".json": "pd.read_json",
        ".jsonl": "lambda p: pd.read_json(p, lines=True)",
        ".parquet": "pd.read_parquet",
    }.get(suffix, "pd.read_csv")

    return textwrap.dedent(
        f"""\
        import pandas as pd
        import matplotlib.pyplot as plt

        data_path = r"{path}"
        df = {reader}(data_path)

        print(df.shape)
        print(df.dtypes)
        print(df.head())
        print(df.describe(include="all"))
        """
    )


def inspect_dataset(file_obj):
    path = _to_path(file_obj)
    if path is None:
        return (
            pd.DataFrame(),
            "Upload a dataset to inspect schema, sample rows, and quality signals.",
            "",
            "",
        )

    try:
        df, extra = _read_table(path)
        preview = df.head(25)
        profile = _build_profile_markdown(path, df, extra)
        code = _starter_code(path, df)
        context = json.dumps(
            {
                "file_name": path.name,
                "file_path": str(path),
                "file_suffix": path.suffix.lower(),
                "shape": [int(len(df)), int(len(df.columns))],
                "columns": [str(col) for col in df.columns],
                "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
                "profile_markdown": profile,
            },
            ensure_ascii=False,
        )
        return preview, profile, code, context
    except Exception as exc:
        return (
            pd.DataFrame(),
            f"Could not inspect `{path.name}`: {exc}",
            "",
            "",
        )


def _chat_stream(model, tokenizer, query, history, data_context):
    conversation = [{"role": "system", "content": SYSTEM_PROMPT}]
    if data_context:
        conversation.append(
            {
                "role": "user",
                "content": "Current uploaded dataset profile:\n" + data_context,
            }
        )

    for item in history:
        if item.get("role") in {"user", "assistant"}:
            conversation.append({"role": item["role"], "content": item["content"]})
    conversation.append({"role": "user", "content": query})

    input_text = _apply_chat_template(tokenizer, conversation)
    inputs = _prepare_text_inputs(tokenizer, input_text, model)
    streamer = TextIteratorStreamer(
        tokenizer=_decode_tokenizer(tokenizer),
        skip_prompt=True,
        timeout=60.0,
        skip_special_tokens=True,
    )
    generation_kwargs = {**inputs, "streamer": streamer}
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()

    for new_text in streamer:
        yield new_text


def _apply_chat_template(tokenizer, conversation, enable_thinking=False):
    try:
        return tokenizer.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=False,
        )


def _decode_tokenizer(tokenizer):
    return getattr(tokenizer, "tokenizer", tokenizer)


def _model_device(model):
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


def _prepare_text_inputs(tokenizer, input_text, model):
    device = _model_device(model)
    if hasattr(tokenizer, "image_processor"):
        inputs = tokenizer(text=[input_text], return_tensors="pt")
    else:
        inputs = tokenizer([input_text], return_tensors="pt")
    return inputs.to(device)


def _clean_model_text(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
    return text.strip()


def _model_generate_once(
    model,
    tokenizer,
    conversation,
    max_new_tokens=1536,
    do_sample=False,
    temperature=None,
    top_p=None,
):
    input_text = _apply_chat_template(tokenizer, conversation, enable_thinking=False)
    inputs = _prepare_text_inputs(tokenizer, input_text, model)
    generation_kwargs = {
        **inputs,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
    }
    if temperature is not None:
        generation_kwargs["temperature"] = temperature
    if top_p is not None:
        generation_kwargs["top_p"] = top_p
    generated_ids = model.generate(
        **generation_kwargs,
    )
    generated_ids = [
        output_ids[len(input_ids) :]
        for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    decoder = _decode_tokenizer(tokenizer)
    return _clean_model_text(decoder.batch_decode(generated_ids, skip_special_tokens=True)[0])


def _extract_python_code(text):
    matches = re.findall(r"```(?:python|py)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return matches[0].strip()
    if "import pandas" in text or "pd." in text:
        return text.strip()
    return ""


def _blocked_code_reason(code):
    blocked_patterns = [
        r"\bos\.",
        r"\bsubprocess\b",
        r"\bshutil\b",
        r"\brequests\b",
        r"\burllib\b",
        r"\bsocket\b",
        r"\bopen\s*\(",
        r"\binput\s*\(",
        r"\beval\s*\(",
        r"\bexec\s*\(",
        r"\b__import__\s*\(",
        r"\bremove\s*\(",
        r"\bunlink\s*\(",
        r"\brmtree\s*\(",
    ]
    for pattern in blocked_patterns:
        if re.search(pattern, code):
            return f"Blocked unsafe pattern: `{pattern}`"
    return ""


def _execute_analysis_code(code, data_context):
    ctx = _decode_data_context(data_context)
    file_path = Path(ctx.get("file_path", ""))
    if not file_path.exists():
        return {
            "ok": False,
            "stdout": "",
            "error": "No uploaded dataset path is available for execution.",
            "chart_path": None,
            "table": pd.DataFrame(),
        }

    reason = _blocked_code_reason(code)
    if reason:
        return {
            "ok": False,
            "stdout": "",
            "error": reason,
            "chart_path": None,
            "table": pd.DataFrame(),
        }

    run_dir = Path(__file__).resolve().parent / ".agent_runs"
    run_dir.mkdir(exist_ok=True)
    chart_path = run_dir / "latest_chart.png"
    if chart_path.exists():
        chart_path.unlink()

    stdout = io.StringIO()
    namespace = {
        "DATA_PATH": str(file_path),
        "CHART_PATH": str(chart_path),
        "pd": pd,
        "sqlite3": sqlite3,
        "__builtins__": {
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "dict": dict,
            "enumerate": enumerate,
            "float": float,
            "int": int,
            "len": len,
            "list": list,
            "max": max,
            "min": min,
            "print": print,
            "range": range,
            "round": round,
            "set": set,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
            "__import__": __import__,
        },
    }

    try:
        with redirect_stdout(stdout):
            exec(code, namespace)
        table = pd.DataFrame()
        for key in ("result", "result_df", "output", "answer_df"):
            value = namespace.get(key)
            if isinstance(value, pd.DataFrame):
                table = value.head(200)
                break
            if isinstance(value, pd.Series):
                table = value.reset_index().head(200)
                break
        return {
            "ok": True,
            "stdout": stdout.getvalue().strip(),
            "error": "",
            "chart_path": str(chart_path) if chart_path.exists() else None,
            "table": table,
        }
    except Exception:
        return {
            "ok": False,
            "stdout": stdout.getvalue().strip(),
            "error": traceback.format_exc(limit=6),
            "chart_path": None,
            "table": pd.DataFrame(),
        }


def _short_execution_text(execution):
    parts = [f"success={execution['ok']}"]
    if execution.get("stdout"):
        parts.append("stdout:\n" + execution["stdout"][:5000])
    if execution.get("error"):
        parts.append("error:\n" + execution["error"][:3000])
    if execution.get("chart_path"):
        parts.append(f"chart_path={execution['chart_path']}")
    return "\n\n".join(parts)


def _general_chat_answer(model, tokenizer, query, history):
    conversation = [{"role": "system", "content": GENERAL_CHAT_PROMPT}]
    for item in history[:-1]:
        if item.get("role") in {"user", "assistant"}:
            conversation.append({"role": item["role"], "content": item["content"]})
    conversation.append({"role": "user", "content": query})
    return _model_generate_once(
        model,
        tokenizer,
        conversation,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.6,
        top_p=0.9,
    )


def _agent_answer(model, tokenizer, query, history, data_context):
    ctx = _decode_data_context(data_context)
    if model is None or tokenizer is None:
        response = _mock_response(query, data_context)
        return response, "", pd.DataFrame(), None, "Mock mode: no backend execution."

    if not ctx.get("file_path"):
        response = _general_chat_answer(model, tokenizer, query, history)
        return response, "", pd.DataFrame(), None, "General chat mode: local Qwen model used; tool execution did not run."

    planner_messages = [
        {"role": "system", "content": PLANNER_PROMPT},
        {"role": "user", "content": "Dataset profile:\n" + data_context},
        {"role": "user", "content": "User question:\n" + query},
    ]
    planner_response = _model_generate_once(model, tokenizer, planner_messages)
    code = _extract_python_code(planner_response)
    if not code:
        return (
            planner_response,
            "",
            pd.DataFrame(),
            None,
            "Planner did not return executable Python code.",
        )

    execution = _execute_analysis_code(code, data_context)
    retries = 0
    while not execution["ok"] and retries < MAX_TOOL_RETRIES:
        retries += 1
        repair_messages = planner_messages + [
            {"role": "assistant", "content": f"```python\n{code}\n```"},
            {
                "role": "user",
                "content": (
                    "The code failed. Return one corrected executable Python code block.\n\n"
                    + _short_execution_text(execution)
                ),
            },
        ]
        repaired = _model_generate_once(model, tokenizer, repair_messages)
        repaired_code = _extract_python_code(repaired)
        if not repaired_code or repaired_code == code:
            break
        code = repaired_code
        execution = _execute_analysis_code(code, data_context)

    final_messages = [
        {"role": "system", "content": FINALIZER_PROMPT},
        {"role": "user", "content": "Dataset profile:\n" + data_context},
        {"role": "user", "content": "User question:\n" + query},
        {"role": "assistant", "content": f"Generated code:\n```python\n{code}\n```"},
        {"role": "user", "content": "Execution output:\n" + _short_execution_text(execution)},
    ]
    final_answer = _model_generate_once(model, tokenizer, final_messages)
    return final_answer, code, execution["table"], execution["chart_path"], _short_execution_text(execution)


def _mock_response(query, data_context):
    has_data = bool(data_context)
    dataset_line = "I can use the uploaded dataset profile." if has_data else "No dataset is loaded yet."
    return textwrap.dedent(
        f"""\
        **Analysis plan**

        {dataset_line}

        1. Inspect schema, missing values, and sample rows.
        2. Convert the question into pandas or SQL operations.
        3. Produce a compact result table and, when useful, one chart.
        4. Summarize the answer with assumptions and data-quality caveats.

        **User question**

        {query}

        This is frontend mock mode. Start the app without `--mock` to stream answers from the local Qwen checkpoint.
        """
    )


def _gc():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _launch_demo(args, model, tokenizer):
    def predict(query, chatbot, task_history, data_context):
        if not query or not query.strip():
            yield chatbot, task_history, gr.update(), gr.update(), gr.update(), gr.update()
            return

        has_dataset = bool(_decode_data_context(data_context).get("file_path"))
        user_message = {"role": "user", "content": query}
        assistant_message = {
            "role": "assistant",
            "content": (
                "Running the data-agent loop: planning, executing, and summarizing..."
                if has_dataset
                else "General chat mode: answering without dataset tools..."
            ),
        }
        chatbot = chatbot + [user_message, assistant_message]
        task_history = task_history + [user_message]
        yield chatbot, task_history, gr.update(), gr.update(), gr.update(), (
            "Agent loop started." if has_dataset else "General chat mode started."
        )

        try:
            response, code, table, chart_path, run_log = _agent_answer(
                model, tokenizer, query, task_history, data_context
            )
        except Exception:
            run_log = traceback.format_exc(limit=8)
            response = (
                "The backend raised an exception while answering this request.\n\n"
                "Check the Run log panel or the VS Code terminal for details.\n\n"
                f"```text\n{run_log}\n```"
            )
            code = ""
            table = pd.DataFrame()
            chart_path = None
        chatbot[-1] = {"role": "assistant", "content": response}
        task_history = task_history + [{"role": "assistant", "content": response}]
        yield chatbot, task_history, code, table, chart_path, run_log

    def regenerate(chatbot, task_history, data_context):
        if len(task_history) < 2:
            yield chatbot, task_history, gr.update(), gr.update(), gr.update(), gr.update()
            return
        last_user = None
        new_history = []
        for item in task_history[:-2]:
            new_history.append(item)
        for item in reversed(task_history):
            if item.get("role") == "user":
                last_user = item["content"]
                break
        if not last_user:
            yield chatbot, task_history, gr.update(), gr.update(), gr.update(), gr.update()
            return
        trimmed_chatbot = chatbot[:-2] if len(chatbot) >= 2 else []
        yield from predict(last_user, trimmed_chatbot, new_history, data_context)

    def reset_user_input():
        return gr.update(value="")

    def reset_state():
        _gc()
        return [], []

    with gr.Blocks(title="Qwen Data Agent") as demo:
        with gr.Column(elem_classes="app-shell"):
            gr.HTML(
                """
                <div class="topbar">
                  <div class="topbar-row">
                    <div class="brand-wrap">
                      <div class="brand-mark">DA</div>
                      <div class="brand-copy">
                        <h1>Qwen Data Agent</h1>
                        <p>Local laptop demo for dataset-aware analysis, code generation, and report-ready answers.</p>
                      </div>
                    </div>
                    <div class="topbar-actions">
                      <span class="pill"><strong>Model</strong> official Qwen checkpoint</span>
                      <span class="pill"><strong>Mode</strong> local deployment</span>
                      <span class="pill"><strong>Inputs</strong> CSV / Excel / JSON / SQLite</span>
                    </div>
                  </div>
                </div>
                """
            )

            with gr.Row(elem_classes="workspace-grid", equal_height=False):
                with gr.Column(scale=3, min_width=280):
                    with gr.Group(elem_classes="panel"):
                        gr.HTML(
                            """
                            <div class="panel-title">
                              <span>Workspace</span>
                            </div>
                            <div class="panel-subtitle">Load a file, inspect the schema, and keep the agent grounded in the dataset.</div>
                            """
                        )
                        file_input = gr.File(
                            label="Upload data file",
                            file_count="single",
                            file_types=[
                                ".csv",
                                ".tsv",
                                ".xlsx",
                                ".xls",
                                ".json",
                                ".jsonl",
                                ".parquet",
                                ".sqlite",
                                ".db",
                            ],
                            elem_classes="upload-card",
                        )
                        gr.HTML(
                            f"""
                            <div class="status-list" style="margin-top: 12px;">
                              <span class="status-chip"><strong>Scope</strong> dataset aware</span>
                              <span class="status-chip"><strong>Use</strong> analysis + code</span>
                            </div>
                            """
                        )

                    with gr.Group(elem_classes="panel"):
                        gr.HTML(
                            """
                            <div class="panel-title">
                              <span>Prompt library</span>
                            </div>
                            <div class="panel-subtitle">Quick starts that feel closer to a studio than a blank textbox.</div>
                            """
                        )
                        with gr.Column(elem_classes="stack"):
                            prompt_buttons = []
                            for preset in PROMPT_PRESETS:
                                btn = gr.Button(preset["label"], elem_classes="chip-btn")
                                prompt_buttons.append((btn, preset["text"]))
                        gr.HTML(
                            f'<div class="compact-note" style="margin-top: 12px;">Supported formats: {SUPPORTED_FILES}</div>'
                        )

                with gr.Column(scale=6, min_width=520):
                    with gr.Group(elem_classes="chat-frame"):
                        with gr.Row(elem_classes="chat-head"):
                            with gr.Column(scale=8):
                                gr.HTML(
                                    """
                                    <h2>Conversation</h2>
                                    <p>Ask a question in natural language. The model should answer with analysis steps, code, and a concise conclusion.</p>
                                    """
                                )
                            with gr.Column(scale=3):
                                gr.HTML(
                                    """
                                    <div class="status-list" style="justify-content:flex-end;">
                                      <span class="status-chip"><strong>Status</strong> ready</span>
                                    </div>
                                    """
                                )

                        chatbot = gr.Chatbot(
                            label=None,
                            elem_classes="data-agent-chat",
                            height=560,
                            render_markdown=True,
                            value=[
                                {
                                    "role": "assistant",
                                    "content": (
                                        "Hi, I am Qwen Data Agent. You can chat normally here, "
                                        "or upload a dataset to switch into analysis mode."
                                    ),
                                }
                            ],
                        )

                        with gr.Row(elem_classes="composer-row"):
                            query = gr.Textbox(
                                lines=2,
                                label=None,
                                placeholder="Ask about patterns, outliers, correlations, model features, or SQL queries...",
                            )

                        with gr.Row():
                            submit_btn = gr.Button("Send", variant="primary", elem_classes="primary-btn")
                            regen_btn = gr.Button("Regenerate", elem_classes="secondary-btn")
                            empty_btn = gr.Button("New chat", elem_classes="secondary-btn")

                with gr.Column(scale=3, min_width=320):
                    with gr.Group(elem_classes="panel"):
                        gr.HTML(
                            """
                            <div class="panel-title">
                              <span>Dataset profile</span>
                            </div>
                            <div class="panel-subtitle">Schema, missingness, and a compact preview appear here after upload.</div>
                            """
                        )
                        profile_box = gr.Markdown(
                            "Upload a dataset to inspect schema, sample rows, and quality signals.",
                            label="Dataset profile",
                        )
                        data_preview = gr.Dataframe(
                            label="Preview rows",
                            interactive=False,
                            wrap=True,
                            max_height=240,
                        )

                    with gr.Group(elem_classes="panel"):
                        gr.HTML(
                            """
                            <div class="panel-title">
                              <span>Generated starter code</span>
                            </div>
                            <div class="panel-subtitle">This is the scaffold the backend can expand into executable analysis.</div>
                            """
                        )
                        starter_code = gr.Code(
                            label=None,
                            language="python",
                            lines=12,
                            interactive=False,
                            value="# Upload a dataset to generate starter inspection code.",
                        )

                    with gr.Tabs(elem_classes="output-tabs"):
                        with gr.Tab("Result table"):
                            result_table = gr.Dataframe(
                                label="Execution result placeholder",
                                interactive=False,
                                value=pd.DataFrame(
                                    {
                                        "stage": ["frontend", "agent loop", "execution"],
                                        "status": ["ready", "next step", "next step"],
                                        "note": [
                                            "UI accepts data and questions.",
                                            "Backend will connect model planning with tool calls.",
                                            "Pandas/SQL execution will fill this table.",
                                        ],
                                    }
                                ),
                            )
                        with gr.Tab("Chart"):
                            chart_output = gr.Image(
                                label="Generated chart",
                                type="filepath",
                                interactive=False,
                            )
                        with gr.Tab("Run log"):
                            run_log = gr.Markdown(
                                "- Dataset inspection is active.\n"
                                "- Model chat streams from the selected checkpoint unless `--mock` is used.\n"
                                "- Code execution and chart rendering are now connected to the agent loop."
                            )

            task_history = gr.State([])
            data_context = gr.State("")

            file_input.change(
                inspect_dataset,
                inputs=file_input,
                outputs=[data_preview, profile_box, starter_code, data_context],
                show_progress=True,
            )

            submit_btn.click(
                predict,
                [query, chatbot, task_history, data_context],
                [chatbot, task_history, starter_code, result_table, chart_output, run_log],
                show_progress=True,
            )
            submit_btn.click(reset_user_input, [], [query])
            query.submit(
                predict,
                [query, chatbot, task_history, data_context],
                [chatbot, task_history, starter_code, result_table, chart_output, run_log],
                show_progress=True,
            )
            query.submit(reset_user_input, [], [query])
            empty_btn.click(reset_state, outputs=[chatbot, task_history], show_progress=True)
            regen_btn.click(
                regenerate,
                [chatbot, task_history, data_context],
                [chatbot, task_history, starter_code, result_table, chart_output, run_log],
                show_progress=True,
            )

            for btn, prompt_text in prompt_buttons:
                btn.click(lambda prompt=prompt_text: prompt, inputs=[], outputs=query)

            gr.HTML(
                """
                <div class="footer-note">
                  This front end is adapted from the official Qwen Gradio demo and shaped to feel closer to a modern LLM studio.
                </div>
                """
            )

    demo.queue().launch(
        css=APP_CSS,
        theme=gr.themes.Soft(),
        share=args.share,
        inbrowser=args.inbrowser,
        server_port=args.server_port,
        server_name=args.server_name,
    )


def main():
    args = _get_args()
    model, tokenizer = _load_model_tokenizer(args)
    _launch_demo(args, model, tokenizer)


if __name__ == "__main__":
    main()
