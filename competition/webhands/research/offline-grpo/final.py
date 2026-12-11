"""One fresh SFT, followed by one or two offline-GRPO fits on frozen, paired rewards."""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

BASE="openai/gpt-oss-20b"
PIN="6cee5e81ee83917806bbde320786a8fb61efebee"
DATA="nikkuisgoodboy/webhands-phase2-mixed"
DATA_REV="3a2d771ad6845a13a93005ee59d8fc25b73becaa"
TRAIN="73ede67aa1101ae5939f826c78193f3a36df81ecba346fb5d19730920b22d437"
VAL="7ac13cb3d065a0bdffdd8f72a462ae382dc7756fb63f1107b5a59a19ae11ac7c"
DESIGN="85cc1a1dad5343df3fdecad253dca8c4525c50d533c24ce28b0eec19c6b1dea0"
TEMPLATE="jinja-templates/gpt-oss/gpt-oss-harmony.jinja"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def records(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def dump(path,value):
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(value,allow_nan=False,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    temp.replace(path)


def verify_inputs(inputs):
    receipt=json.loads((inputs/"training-inputs.json").read_bytes())
    names={"corrections.jsonl","A.jsonl","B.jsonl","reward-audit.jsonl"}
    if set(receipt["files"])!=names or digest(inputs/"design.json")!=DESIGN or receipt["design_sha256"]!=DESIGN:
        raise ValueError("Frozen study or training inventory changed")
    for name,h in receipt["files"].items():
        if digest(inputs/name)!=h:
            raise ValueError("Changed frozen rows: "+name)
    a,b,audit=[records(inputs/n) for n in ("A.jsonl","B.jsonl","reward-audit.jsonl")]
    if min(receipt["informative"].values())<1 or not len(a)==len(b)==len(audit)==receipt["groups"]:
        raise ValueError("Incomplete matched comparison")
    for left,right,meta in zip(a,b,audit,strict=True):
        if ({k:v for k,v in left.items() if k!="rewards"}!={k:v for k,v in right.items() if k!="rewards"} or
            left["rewards"]!=meta["a"] or right["rewards"]!=meta["b"] or len(left["completions"])!=4 or
            right["rewards"]!=[v-0.25*int(r["flagged"]) for v,r in zip(left["rewards"],meta["wc"],strict=True)]):
            raise ValueError("Arms differ outside the registered reward term")
    return receipt


def run_fit(out,name,entry,cfg,steps):
    import yaml
    directory=out/name
    if directory.exists():
        raise FileExistsError(directory)
    cfg.update(output_dir=str(directory),max_steps=steps,save_steps=steps,save_strategy="steps",
               eval_strategy="no",save_total_limit=1,logging_steps=1,logging_first_step=True,report_to="none")
    recipe=out/(name+".yaml")
    recipe.write_text(yaml.safe_dump(cfg))
    subprocess.run([sys.executable,"-u",entry,str(recipe)],check=True)
    ckpt=directory/f"checkpoint-{steps}"
    state=json.loads((ckpt/"trainer_state.json").read_bytes())
    if (state["global_step"],state["max_steps"])!=(steps,steps):
        raise ValueError("Unexpected final training step")
    logs=[r for r in state["log_history"] if "loss" in r]
    if not logs or any(not math.isfinite(float(r["loss"])) for r in logs):
        raise ValueError("Missing or nonfinite training loss")
    if not any(float(r.get("grad_norm",0))>0 and math.isfinite(float(r["grad_norm"])) for r in logs):
        raise ValueError("No verified nonzero gradient")
    dump(out/(name+"-fit.json"),dict(steps=steps,examples=len(logs),loss_first=logs[0]["loss"],
                                    loss_last=logs[-1]["loss"],trainer_state=digest(ckpt/"trainer_state.json")))
    print("FIT_VERIFIED",name,steps,flush=True)
    return ckpt


def sft_data(inputs,out,receipt):
    from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset
    from huggingface_hub import hf_hub_download
    paths={}
    for split,name,h in (("train","train.jsonl",TRAIN),("validation","val.jsonl",VAL)):
        path=Path(hf_hub_download(DATA,name,repo_type="dataset",revision=DATA_REV))
        if digest(path)!=h:
            raise ValueError("Original split checksum differs")
        paths[split]=str(path)
    dataset=load_dataset("json",data_files=paths)
    if {k:len(v) for k,v in dataset.items()}!={"train":12306,"validation":381}:
        raise ValueError("Original split count differs")
    cols=["messages","tools","reasoning_effort"]
    dataset=dataset.select_columns(cols)
    corrections=records(inputs/"corrections.jsonl")
    if len(corrections)!=receipt["corrections"]:
        raise ValueError("Correction count differs")
    if corrections:
        extra=Dataset.from_list([{c:r[c] for c in cols} for r in corrections],features=dataset["train"].features)
        dataset["train"]=concatenate_datasets([dataset["train"],extra])
    target=out/"sft-data"
    dataset.save_to_disk(str(target))
    return target,len(dataset["train"])


def grpo_data(inputs,out,role,tokenizer):
    from datasets import Dataset, DatasetDict, Features, Json, List, Value
    from halo.data.chat_render import render_chat_template
    from halo.data.conversation import chat_template_kwargs
    from halo.data.pipeline.prompt_completion import render_prompt_completions
    from functools import partial
    rows=records(inputs/(role+".jsonl"))
    features=Features(dict(prompt=Json(),completions=Json(),tools=Value("string"),
                           reasoning_effort=Value("string"),rewards=List(Value("float64"))))
    raw=Dataset.from_list(rows,features=features)
    max_p=max_c=0
    for expected,stored in zip(rows,raw,strict=True):
        if stored!=expected:
            raise ValueError("Arrow changed a sampled completion")
        kw=chat_template_kwargs(stored,interleaved_thinking=False,tools_field="tools",reasoning_effort_field="reasoning_effort")
        p,cs=render_prompt_completions(partial(render_chat_template,tokenizer,**kw),stored["prompt"],
                                       [("completions",c) for c in stored["completions"]])
        lengths=[len(tokenizer.encode(c,add_special_tokens=False)) for c in cs]
        if min(lengths)<1 or any(not c.endswith(("<|call|>","<|return|>")) for c in cs):
            raise ValueError("Unclosed or empty candidate completion")
        max_p=max(max_p,len(tokenizer.encode(p,add_special_tokens=False)))
        max_c=max(max_c,max(lengths))
    if max_p+max_c+4>16384:
        raise ValueError("Context budget would truncate a sampled action")
    target=out/("groups-"+role)
    # A train-only dataset. Halo's placeholder split is unused with evaluation disabled.
    raw.save_to_disk(str(target))
    return target,len(raw),max_p+2,max_c+2


def main():
    import yaml
    from transformers import AutoTokenizer
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("arm",choices=("A","B","both"))
    args=ap.parse_args()
    inputs,out=args.inputs.resolve(),args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    receipt=verify_inputs(inputs)
    recipe=yaml.safe_load((inputs/"sft-recipe.yaml").read_bytes())
    target,n=sft_data(inputs,out,receipt)
    recipe.update(dataset=str(target),model_name_or_path=BASE,model_revision=PIN,num_train_epochs=1,eval_on_start=False,
                  warmup_steps=12,seed=42)
    tokenizer=AutoTokenizer.from_pretrained(BASE,revision=PIN)
    tokenizer.chat_template=Path(TEMPLATE).read_text(encoding="utf-8")
    roles=["A","B"] if args.arm=="both" else [args.arm]
    study=json.loads((inputs/"design.json").read_bytes())["optimization"]
    datasets={role:grpo_data(inputs,out,role,tokenizer) for role in roles}
    # All rendering checks run before the first GPU update.
    parent=run_fit(out,"SFT","scripts/training/sft.py",recipe,math.ceil(n/32))
    weights=json.loads((parent/"model.safetensors.index.json").read_bytes())["weight_map"]
    if not all((parent/p).stat().st_size>0 for p in set(weights.values())):
        raise ValueError("Incomplete common SFT checkpoint")
    dump(out/"parent.json",dict(path=str(parent),index_sha256=digest(parent/"model.safetensors.index.json"),
                               adapter_sha256=digest(parent/"resume_adapter/adapter_model.safetensors")))
    for role in roles:
        target,groups,p,c=datasets[role]
        cfg=dict(model_name_or_path=str(parent),dataset=str(target),tools_field="tools",reasoning_effort_field="reasoning_effort",
                 chat_template=TEMPLATE,force_chat_template=True,reset_sinks=False,attn_implementation="flex_attention",
                 model_init_kwargs={"router_aux_loss_coef":0.0},moe_balancing="none",use_peft=True,lora_r=study["lora_r"],lora_alpha=study["lora_alpha"],
                 lora_dropout=0.0,lora_target_modules=study["attention"],learning_rate=study["learning_rate"],
                 seed=42,data_seed=42,lr_scheduler_type="constant",weight_decay=0.0,
                 per_device_train_batch_size=1,gradient_accumulation_steps=study["gradient_accumulation_steps"],
                 gradient_checkpointing=True,dataset_num_proc=1,kl_beta=0.0,advantage_method=study["advantage_method"],
                 loss_type=study["loss_type"],drop_degenerate_groups=False,max_prompt_length=p,max_completion_length=c)
        ckpt=run_fit(out,role,"scripts/training/grpo/offline.py",cfg,groups)
        candidates=[p for p in [ckpt/"adapter_model.safetensors",ckpt/"resume_adapter/adapter_model.safetensors"] if p.is_file()]
        if len(candidates)!=1:
            raise ValueError("Expected one native attention adapter")
        from safetensors import safe_open
        import torch
        with safe_open(str(candidates[0]),framework="pt",device="cpu") as f:
            keys=[k for k in f.keys() if "lora_B" in k]
            if not keys or not all(torch.isfinite(f.get_tensor(k)).all() for k in keys) or not any(f.get_tensor(k).count_nonzero() for k in keys):
                raise ValueError("Attention adapter has no finite learned update")
        dump(out/(role+"-adapter.json"),dict(path=str(candidates[0].parent),sha256=digest(candidates[0])))
    if len(roles)==2 and json.loads((out/"A-adapter.json").read_bytes())["sha256"]==json.loads((out/"B-adapter.json").read_bytes())["sha256"]:
        print("ARMS_IDENTICAL: check the measured reward signal before making an effect claim",flush=True)


if __name__=="__main__":
    main()
