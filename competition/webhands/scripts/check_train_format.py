"""Check which tokens Halo's SFT trainer puts loss on for our rows, on gpt-oss-20b, before a paid run.

Everything that decides the loss mask is Halo's own code, taken from a Halo checkout (--halo):
  * the SFT config is parsed by Halo's HaloArgumentParser into SFTScriptArguments / SFTConfig / ModelArguments /
    ParallelismArguments (an unknown key is refused there), and checked by data_setup.reject_trl_dataset_prep_args;
  * the tokenizer is loaded by load_processing_class and set up by configure_run_tokenizer, as apply_max_length does;
  * rows are loaded by load_datasets_auto, then rendered, tokenized, length-filtered and packed by the functions
    _prepare_raw_text_splits / prepare_chat_text_split of scripts/training/sft.py and halo/entrypoints/data_setup.py;
  * labels come from the collator scripts/training/sft.py builds (_flat_text_collator -> select_data_collator).
The four functions named from sft.py / data_setup.py are executed verbatim from their source files (extracted with
ast), because importing those two modules pulls in GPU-only kernels (triton) that nothing here calls.

It samples rows from a train.jsonl (agent actions, plain retention rows, retention tool rows), decodes every token whose
label is not -100, and checks it against what each row should train:
  agent row:  <|start|>assistant<|channel|>analysis<|message|>{reasoning}<|end|>
              <|start|>assistant to=functions.{tool}<|channel|>commentary json<|message|>{args}<|call|>
  plain row:  <|start|>assistant<|channel|>analysis<|message|>{thinking}<|end|>
              <|start|>assistant<|channel|>final<|message|>{answer}<|return|>
It also checks the render: system text once as developer "# Instructions", tools once under "# Tools", the
"Reasoning:" level following the row, nothing before the assistant turn trained, and the token length per row.

Usage (from anywhere; the Halo image already has every dependency):
  python check_train_format.py --halo /workspace --data train.jsonl --option A
  python check_train_format.py --halo /workspace --data train.jsonl --option B
  python check_train_format.py --halo /workspace --data train.jsonl --config my_sft.yaml   # the run's own YAML
  add --scan-lengths to render every row of --data and count rows over max_length (Halo drops them).
Options: A = gpt-oss-harmony.jinja with assistant_message_template "<|start|>assistant";
         B = gpt-oss-multiturn.jinja with the shipped recipe's marker "<|start|>assistant<|channel|>final<|message|>".
Only the tokenizer and config files of the model are downloaded, never weights. Exit code 0 when every check passes.
"""

import argparse
import ast
import atexit
import json
import os
import random
import shutil
import sys
import tempfile
import types
from collections import Counter
from pathlib import Path

TOKENIZER_FILES = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
]

OPTIONS = {
    "A": {
        "chat_template": "jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        "force_chat_template": True,
        "assistant_message_template": "<|start|>assistant",
        "tools_field": "tools",
        "reasoning_effort_field": "reasoning_effort",
    },
    "B": {
        "chat_template": "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja",
        "force_chat_template": True,
        "assistant_message_template": "<|start|>assistant<|channel|>final<|message|>",
        "tools_field": "tools",
        "reasoning_effort_field": "reasoning_effort",
    },
}
COMMON = {
    "conversation_field": "messages",
    "train_on_completions_only": True,
    "max_length": 8192,
    "packing": True,
    "per_device_train_batch_size": 1,
    "model_init_kwargs": {"router_aux_loss_coef": 0.001},
}

# Rows to sample: (label, predicate on (row, assistant message), how many).
AGENT_ACTIONS = [
    ("click", 2),
    ("fill", 2),
    ("select_option", 1),
    ("scroll", 1),
    ("goto", 1),
    ("send_msg_to_user", 1),
    ("report_infeasible", 1),
    ("hover", 1),
    ("press", 1),
    ("go_back", 1),
]


def parse_cli():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--halo", required=True, help="Halo checkout (repo root, the competition branch)")
    p.add_argument("--data", required=True, help="train.jsonl to sample rows from (read only)")
    p.add_argument("--option", choices=sorted(OPTIONS), help="built-in config to check")
    p.add_argument("--config", help="an SFT YAML to check instead of --option (dataset/output_dir are overridden)")
    p.add_argument("--tokenizer", default="openai/gpt-oss-20b", help="hub id or local dir with the tokenizer files")
    p.add_argument("--max-length", type=int, default=None, help="override max_length")
    p.add_argument("--no-packing", action="store_true", help="check the padded (unpacked) collator instead")
    p.add_argument("--rows", help="comma-separated 0-based line numbers to check instead of the sample")
    p.add_argument("--n-plain", type=int, default=4)
    p.add_argument("--n-retention-tools", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--show-chars", type=int, default=700, help="characters kept when printing a decoded text")
    p.add_argument("--scan-lengths", action="store_true", help="also render every row and count rows over max_length")
    a = p.parse_args()
    if bool(a.option) == bool(a.config):
        p.error("give exactly one of --option or --config")
    return a


def middle(text: str, keep: int) -> str:
    if len(text) <= keep:
        return text
    half = keep // 2
    return f"{text[:half]} [... {len(text) - 2 * half} chars ...] {text[-half:]}"


# ----------------------------------------------------------------------------------------------- row selection
def row_kind(row: dict, asst: dict) -> str:
    subset = str(row.get("subset") or "")
    if not subset.startswith("retention/"):
        return "agent"
    return "retention_tool_call" if asst.get("tool_calls") else "retention_plain"


def sample_rows(path: str, cli) -> list[tuple[int, str, str]]:
    """``(line number, category, raw line)`` by reservoir sampling per category, streaming the file once."""
    rng = random.Random(cli.seed)
    wanted = {f"agent:{name}": n for name, n in AGENT_ACTIONS}
    wanted.update(
        {
            "plain:if_personas": 1,
            "plain:math": 1,
            "plain:structured": 1,
            "plain:with_system": max(0, cli.n_plain - 3),
            "retention_tool_call": cli.n_retention_tools,
            "retention_tools:tools_listed": max(0, cli.n_retention_tools - 1),
            "retention_tools:tools_empty": 1,
        }
    )
    seen: Counter = Counter()
    picked: dict[str, list[tuple[int, str]]] = {k: [] for k in wanted}
    explicit = None if not cli.rows else {int(x) for x in cli.rows.split(",")}
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if explicit is not None:
                if i in explicit:
                    out.append((i, "explicit", line))
                continue
            row = json.loads(line)
            msgs = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
            asst = msgs[-1]
            kind = row_kind(row, asst)
            cats = []
            if kind == "agent":
                call = asst["tool_calls"][0]
                cats.append(f"agent:{call.get('function', call).get('name')}")
            elif kind == "retention_tool_call":
                cats.append("retention_tool_call")
            else:
                subset = row["subset"].split("/", 1)[1]
                if subset == "tools":
                    tools = json.loads(row["tools"]) if isinstance(row.get("tools"), str) else row.get("tools")
                    cats.append("retention_tools:tools_listed" if tools else "retention_tools:tools_empty")
                else:
                    cats.append(f"plain:{subset}")
                    if msgs[0]["role"] == "system":
                        cats.append("plain:with_system")
            for cat in cats:
                if cat not in wanted:
                    continue
                seen[cat] += 1
                bucket = picked[cat]
                if len(bucket) < wanted[cat]:
                    bucket.append((i, line))
                else:
                    j = rng.randrange(seen[cat])
                    if j < wanted[cat]:
                        bucket[j] = (i, line)
    if explicit is not None:
        return out
    taken = set()
    for cat, bucket in picked.items():
        for i, line in sorted(bucket):
            if i not in taken:
                taken.add(i)
                out.append((i, cat, line))
    missing = {cat: n for cat, n in wanted.items() if n and not picked[cat]}
    if missing:
        print(f"NOTE: no rows found for {sorted(missing)} in {path}")
    return out


# ----------------------------------------------------------------------------------------------- Halo glue
def import_halo(halo_root: Path):
    sys.path.insert(0, str(halo_root))
    try:
        import resource  # noqa: F401  POSIX only; used by Halo's datatrove token-folder reader, not on this path
    except ImportError:
        sys.modules["resource"] = types.ModuleType("resource")
        print("NOTE: stubbed the POSIX-only stdlib module 'resource' (not available on this OS).")
    import halo  # noqa: F401  process defaults Halo sets before torch/transformers

    mods = types.SimpleNamespace()
    from trl import SFTConfig

    from halo.config_validation import reject_non_default_args, reject_unsupported_args
    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments
    from halo.data.chat_render import render_conversation
    from halo.data.collators.collator_rules import evaluation_batch_size
    from halo.data.collators.factory import select_data_collator
    from halo.data.conversation import resolve_json_value, template_column_kwargs
    from halo.data.pipeline.coordinated_map import coordinated_map_and_filter, coordinated_pack, resolve_map_num_proc
    from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs
    from halo.data.sources.loading import load_datasets_auto
    from halo.data.turn_markers import resolve_eos_token_ids
    from halo.model_loading.tokenizer_setup import configure_run_tokenizer, load_processing_class
    from halo.runtime.consensus import agree_probe_across_ranks

    mods.__dict__.update({k: v for k, v in locals().items() if k not in ("mods", "halo_root")})

    import logging

    from halo.runtime.ranks import is_global_main_process

    namespace = {
        "logger": logging.getLogger("halo.check_train_format"),
        "is_global_main_process": is_global_main_process,
        **{k: v for k, v in vars(mods).items()},
    }
    funcs = {}
    funcs.update(
        exec_halo_functions(
            halo_root / "halo" / "entrypoints" / "data_setup.py",
            ["reject_trl_dataset_prep_args", "prepare_chat_text_split"],
            namespace,
        )
    )
    funcs.update(
        exec_halo_functions(
            halo_root / "scripts" / "training" / "sft.py",
            ["_reject_empty_split", "_prepare_raw_text_splits", "_flat_text_collator"],
            namespace,
        )
    )
    mods.__dict__.update(funcs)
    return mods


def exec_halo_functions(path: Path, names: list[str], namespace: dict) -> dict:
    """Define ``names`` from ``path``'s source in ``namespace``, unchanged, without importing the module."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
            found[node.name] = namespace[node.name]
    missing = sorted(set(names) - set(found))
    if missing:
        raise SystemExit(f"{path} no longer defines {missing}; update this script to the Halo version in use.")
    return found


def resolve_tokenizer_dir(spec: str, cache_dir: str) -> str:
    if os.path.isdir(spec):
        return spec
    from huggingface_hub import snapshot_download

    return snapshot_download(spec, local_dir=os.path.join(cache_dir, spec.replace("/", "__")), allow_patterns=TOKENIZER_FILES)


def build_values(cli, halo_root: Path, sample_path: str, out_dir: str) -> dict:
    if cli.config:
        from ruamel.yaml import YAML

        with open(cli.config, encoding="utf-8") as f:
            values = dict(YAML(typ="safe").load(f))
    else:
        values = {**COMMON, **OPTIONS[cli.option]}
    template = values.get("chat_template")
    if isinstance(template, str) and template.endswith((".jinja", ".jinja2", ".j2")) and not os.path.isabs(template):
        values["chat_template"] = str(halo_root / template)
    if cli.max_length:
        values["max_length"] = cli.max_length
    if cli.no_packing:
        values["packing"] = False
    values.update(
        {
            "dataset": sample_path,
            "output_dir": out_dir,
            "report_to": "none",
            "dataset_num_proc": 1,
            "eval_strategy": "no",
        }
    )
    values.pop("test_size", None)
    import torch

    if not torch.cuda.is_available():
        values["use_cpu"] = True  # TrainingArguments refuses bf16 without a GPU; nothing on the data path reads it
    return values


def parse_halo_config(h, values: dict):
    parser = h.HaloArgumentParser([h.SFTScriptArguments, h.SFTConfig, h.ModelArguments, h.ParallelismArguments])
    return parser.parse_dict(dict(values))


# ----------------------------------------------------------------------------------------------- expectations
def intended_text(asst: dict) -> str:
    """What the row should train, marker included (Halo's completion spans start at the marker)."""
    calls = asst.get("tool_calls") or []
    if calls:
        fn = calls[0].get("function", calls[0])
        args = fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"], ensure_ascii=False)
        text = ""
        if asst.get("content"):
            text += "<|start|>assistant<|channel|>analysis<|message|>" + asst["content"] + "<|end|>"
        return text + f"<|start|>assistant to=functions.{fn['name']}<|channel|>commentary json<|message|>{args}<|call|>"
    if "thinking" in asst:
        return (
            "<|start|>assistant<|channel|>analysis<|message|>" + asst["thinking"] + "<|end|>"
            "<|start|>assistant<|channel|>final<|message|>" + asst["content"] + "<|return|>"
        )
    return "<|start|>assistant<|channel|>final<|message|>" + asst["content"] + "<|return|>"


def spans_of(positions: list[int]) -> list[tuple[int, int]]:
    spans = []
    for p in positions:
        if spans and p == spans[-1][1] + 1:
            spans[-1][1] = p
        else:
            spans.append([p, p])
    return [tuple(s) for s in spans]


def check_render(text: str, row: dict, msgs: list, tools, effort) -> tuple[list[str], list[str]]:
    """Failures and warnings about the rendered prompt."""
    fails, warns = [], []
    if msgs[0]["role"] == "system":
        sys_text = msgs[0]["content"]
        if text.count(sys_text) != 1:
            fails.append(f"system text occurs {text.count(sys_text)}x")
        if "<|start|>developer<|message|># Instructions\n\n" + sys_text not in text:
            fails.append('system text not rendered as developer "# Instructions"')
        for marker in ("namespace functions", '"parameters"', "type click"):
            if marker in sys_text:
                fails.append(f"system text itself carries tool schemas ({marker!r}): duplicated with # Tools")
    if isinstance(tools, list) and tools:
        if text.count("# Tools") != 1 or text.count("namespace functions {") != 1:
            fails.append(f'"# Tools" x{text.count("# Tools")}, "namespace functions" x{text.count("namespace functions {")}')
        names = [t.get("function", t).get("name") for t in tools]
        off = [n for n in names if text.count(f"type {n} =") != 1]
        if off:
            fails.append(f"{len(off)} of {len(names)} tools not declared exactly once (e.g. {off[0]})")
    else:
        if "# Tools" in text:
            fails.append('"# Tools" rendered for a row with no tools')
    if effort:
        if f"Reasoning: {effort}\n" not in text or text.count("Reasoning: ") != 1:
            fails.append(f"system header does not say 'Reasoning: {effort}' once")
    return fails, warns


# ----------------------------------------------------------------------------------------------- main
def main():
    cli = parse_cli()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    halo_root = Path(cli.halo).resolve()
    work = tempfile.mkdtemp(prefix="check_train_format_")
    atexit.register(shutil.rmtree, work, ignore_errors=True)
    os.environ.setdefault("HALO_DATASET_NUM_PROC", "1")
    os.environ["HF_DATASETS_CACHE"] = os.path.join(work, "datasets_cache")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    picked = sample_rows(cli.data, cli)
    sample_path = os.path.join(work, "sample.jsonl")
    with open(sample_path, "w", encoding="utf-8") as f:
        for _, _, line in picked:
            f.write(line if line.endswith("\n") else line + "\n")
    rows = [json.loads(line) for _, _, line in picked]
    print(f"Sampled {len(rows)} rows from {cli.data}")

    h = import_halo(halo_root)
    import datasets
    from transformers import AutoConfig, GenerationConfig

    datasets.disable_progress_bars()
    failures: list[str] = []
    label = cli.config or f"Option {cli.option}"

    # --- config keys, through Halo's own parser and refusals
    values = build_values(cli, halo_root, sample_path, os.path.join(work, "out"))
    print(f"\n=== {label}: SFT keys checked by Halo's parser ===")
    for k in sorted(values):
        if k not in ("dataset", "output_dir", "report_to", "dataset_num_proc", "eval_strategy", "use_cpu"):
            print(f"  {k}: {values[k]!r}")
    args, sft_config, model_args, dist_args = parse_halo_config(h, values)
    h.reject_trl_dataset_prep_args(
        "Halo SFT", sft_config, render_remedy="it renders conversation_field itself"
    )
    probe = {k: v for k, v in values.items() if k not in ("chat_template", "force_chat_template")}
    probe["chat_template_path"] = values.get("chat_template")
    try:
        _, probe_sft, _, _ = parse_halo_config(h, probe)
        h.reject_trl_dataset_prep_args("Halo SFT", probe_sft, render_remedy="it renders conversation_field itself")
        print("  NOTE: chat_template_path was accepted")
    except Exception as exc:  # the expected refusal
        print(f"  chat_template_path instead of chat_template -> refused: {str(exc).splitlines()[0][:220]}")

    # --- tokenizer, as the run sets it up (load_processing_class -> apply_max_length -> configure_run_tokenizer)
    tok_dir = resolve_tokenizer_dir(cli.tokenizer, os.path.join(work, "hub"))
    tokenizer = h.load_processing_class(tok_dir)
    try:
        tokenizer = h.configure_run_tokenizer(args, None, tokenizer, sft_config.max_length, embeddings_sharded=lambda m: False)
    except ValueError as exc:
        msg = str(exc).splitlines()[0]
        failures.append(f"Halo refuses the config: {msg[:300]}")
        print(f"\nHALO REFUSES THIS CONFIG: {msg}")
        if args.reasoning_effort_field and "reasoning_effort_field" in msg:
            print("  -> continuing WITHOUT reasoning_effort_field to show what this template would train")
            args.reasoning_effort_field = None
            tokenizer = h.configure_run_tokenizer(
                args, None, h.load_processing_class(tok_dir), sft_config.max_length, embeddings_sharded=lambda m: False
            )
        else:
            raise
    tokenizer.padding_side = "right"  # apply_text_path_padding_side for a text run

    hf_config = AutoConfig.from_pretrained(tok_dir)
    generation_config = GenerationConfig.from_pretrained(tok_dir)
    attn = getattr(model_args, "attn_implementation", None) or "flash_attention_2"
    hf_config._attn_implementation = attn  # the loaded model's backend; packing needs a flash one
    eos_ids = h.resolve_eos_token_ids(tokenizer, hf_config, generation_config)

    # --- rows: load, render, tokenize, drop over-length, pack: the run's own functions
    ds, _ = h.load_datasets_auto(
        args.dataset, None, None, conversation_field=args.conversation_field, template_columns=h.template_column_kwargs(args)
    )
    if "test" not in ds:
        ds["test"] = ds["train"].select([])
    train_dataset, _, _ = h._prepare_raw_text_splits(ds, args, sft_config, tokenizer, hf_config, generation_config)

    parallelism = types.SimpleNamespace(cp_size=1, is_cp_mode=False, pp_size=1)  # single node, no CP/PP
    collator = h._flat_text_collator(
        args,
        sft_config,
        tokenizer,
        parallelism,
        hf_config,
        generation_config,
        packs_rows=sft_config.packing,
        masks_completions=args.train_on_completions_only,
    )
    bounds = getattr(collator, "span_bounds", None)
    names = lambda ids: tokenizer.convert_ids_to_tokens(sorted(ids)) if ids else ids  # noqa: E731
    print(f"\n=== Collator: {type(collator).__name__} ===")
    print(f"  eos/terminators: {names(eos_ids)}")
    print(f"  marker: {args.assistant_message_template!r} -> {tokenizer.encode(args.assistant_message_template, add_special_tokens=False)}")
    if bounds is not None:
        print(
            f"  span bounds: turn_opener={names([bounds.turn_opener]) if bounds.turn_opener is not None else None}, "
            f"segment_closer={names([bounds.segment_closer]) if bounds.segment_closer is not None else None}, "
            f"injected_block={bounds.injected_block}"
        )

    # --- collate each packed row and cut it back into documents
    documents = []  # (input_ids list, labels list)
    for i in range(len(train_dataset)):
        example = train_dataset[i]
        batch = collator([example])
        ids, labels = batch["input_ids"][0].tolist(), batch["labels"][0].tolist()
        lengths = example.get("seq_lengths") or [len(ids)]
        offset = 0
        for n in lengths:
            documents.append((ids[offset : offset + n], labels[offset : offset + n]))
            offset += n

    render_kwargs = h.text_render_kwargs(args)
    report = []
    shown = {}
    for (line_no, cat, _), row in zip(picked, rows, strict=True):
        msgs = h.resolve_json_value(row[args.conversation_field])
        asst = msgs[-1]
        kind = row_kind(row, asst)
        tools = h.resolve_json_value(row.get(args.tools_field)) if args.tools_field else None
        effort = row.get(args.reasoning_effort_field) if args.reasoning_effort_field else None
        own = h.build_chat_row_processor(
            tokenizer=tokenizer, max_length=10**9, eos_token_ids=eos_ids, **render_kwargs
        )(dict(row))["input_ids"]
        prompt_text = h.render_conversation(tokenizer, [dict(m) for m in msgs[:-1]], row, **render_kwargs)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        doc = next((d for d in documents if d[0] == own), None)
        entry = {"line": line_no, "cat": cat, "kind": kind, "tokens": len(own), "fails": [], "warns": []}
        if len(asst.get("tool_calls") or []) > 1:
            entry["warns"].append(f"{len(asst['tool_calls'])} tool calls: the template renders only the first")
        if doc is None:
            entry["fails"].append(
                f"row not in the training data ({len(own)} tokens > max_length {sft_config.max_length}: dropped)"
                if len(own) > sft_config.max_length
                else "row not found among the collated documents"
            )
            report.append(entry)
            continue
        ids, labels = doc
        trained = [p for p, lab in enumerate(labels) if lab != -100]
        if any(labels[p] != ids[p] for p in trained):
            entry["fails"].append("a label differs from its input id")
        text = tokenizer.decode(ids, skip_special_tokens=False)
        trained_text = "".join(tokenizer.decode([ids[p] for p in range(a, b + 1)], skip_special_tokens=False) for a, b in spans_of(trained))
        want = intended_text(asst)
        entry.update(trained=len(trained), spans=len(spans_of(trained)), trained_text=trained_text, text=text)
        if not trained:
            entry["fails"].append("NOTHING TRAINED")
        elif trained_text != want:
            entry["fails"].append("trained text != intended (analysis + call / analysis + final)")
        if ids[: len(prompt_ids)] != prompt_ids:
            entry["warns"].append("prompt render is not a token prefix of the row; prompt-leak check skipped")
        elif trained and trained[0] < len(prompt_ids):
            entry["fails"].append(f"{sum(p < len(prompt_ids) for p in trained)} prompt tokens (system/user) trained")
        f2, w2 = check_render(text, row, msgs, tools, effort)
        entry["fails"] += f2
        entry["warns"] += w2
        report.append(entry)
        shown.setdefault(cat.split(":")[0], entry)

    print(f"\n=== Per row ({label}; max_length {sft_config.max_length}, packing {sft_config.packing}) ===")
    print(f"{'line':>6} {'category':<30} {'eff':<6} {'tokens':>6} {'trained':>7} {'spans':>5}  result")
    for (line_no, cat, _), row, e in zip(picked, rows, report, strict=True):
        status = "PASS" if not e["fails"] else "FAIL: " + "; ".join(e["fails"])
        if e["warns"]:
            status += "  | WARN: " + "; ".join(e["warns"])
        print(
            f"{line_no:>6} {cat:<30} {str(row.get('reasoning_effort')):<6} {e['tokens']:>6} "
            f"{e.get('trained', 0):>7} {e.get('spans', 0):>5}  {status}"
        )
        failures += [f"line {line_no}: {x}" for x in e["fails"]]

    k = cli.show_chars
    for kind, e in shown.items():
        print(f"\n--- {kind} row, line {e['line']} ({e['cat']}): TRAINED TEXT (labels != -100) ---")
        print(middle(e["trained_text"], k))
    if shown:
        first = next(iter(shown.values()))
        cut = first["text"].find("<|start|>user")
        print(f"\n--- line {first['line']}: rendered prompt up to the user turn (untrained) ---")
        print(middle(first["text"][: cut if cut > 0 else 2000], 2 * k))

    if cli.scan_lengths:
        scan_lengths(h, cli.data, tokenizer, eos_ids, render_kwargs, sft_config.max_length)

    print(f"\n=== RESULT {label}: {'PASS' if not failures else f'FAIL ({len(failures)} problems)'} ===")
    for x in failures[:40]:
        print("  -", x)
    sys.exit(0 if not failures else 1)


def scan_lengths(h, path, tokenizer, eos_ids, render_kwargs, max_length):
    process = h.build_chat_row_processor(tokenizer=tokenizer, max_length=10**9, eos_token_ids=eos_ids, **render_kwargs)
    lengths, over = [], Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            n = len(process(row)["input_ids"])
            lengths.append(n)
            if n > max_length:
                over[row_kind(row, h.resolve_json_value(row[render_kwargs["conversation_field"]])[-1])] += 1
    lengths.sort()
    q = lambda f: lengths[min(len(lengths) - 1, int(f * len(lengths)))]  # noqa: E731
    print(
        f"\n=== Token lengths over all {len(lengths)} rows of {path} ===\n"
        f"  p50 {q(0.5)}  p90 {q(0.9)}  p99 {q(0.99)}  max {lengths[-1]};  over max_length {max_length}: "
        f"{sum(over.values())} {dict(over)} (Halo drops these rows)"
    )


if __name__ == "__main__":
    main()
