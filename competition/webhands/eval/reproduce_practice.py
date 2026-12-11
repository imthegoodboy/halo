"""Run the headline practice-site metric on Halo's public gpt-oss vLLM image."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

import yaml
from huggingface_hub import snapshot_download

BASE = "b33183caa566f75af85d7d9d71b53f28ac91bd47"
STOCK = ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee")
TUNED = ("nikkuisgoodboy/webhands-gptoss-20b", "b7241c08426c0953e532ac9facaec6a2010fd50d")


def checkout_model():
    head = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    manifest = yaml.safe_load(Path("competition/submission.yaml").read_bytes())
    if head == BASE:
        return head, STOCK
    if manifest.get("base_commit") == BASE and manifest.get("finetune",{}).get("checkpoint") == "https://huggingface.co/"+TUNED[0]:
        return head, TUNED
    raise ValueError("Checkout does not identify the WebHands entry or its original Halo base")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    started=time.monotonic()
    head,(model,pin)=checkout_model()
    root=Path(__file__).resolve().parents[1]
    out=args.output or Path(tempfile.mkdtemp(prefix="webhands-practice-"))
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Output directory must be empty")
    os.environ["WEBHANDS_TEST_TASKS"]=str(out/"test_tasks.jsonl")
    os.environ["WEBHANDS_QUOTE_RECEIPTS"]="0"
    os.environ["WEBHANDS_RECEIPT_REPORTING"]="0"
    os.environ["WEBHANDS_REVIEW_ACTIONS"]="0"
    deps=root/"vendor"
    sys.path[:0]=[str(root),str(root/"eval"),str(deps)]
    from common import ModelConfig, Policy
    import sites
    env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(root),str(deps))),PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable,"-m","webhands.gen.splits","--out",str(out)],env=env,check=True)
    path=Path(snapshot_download(model,revision=pin,token=False,allow_patterns=["*.safetensors","*.json","*.jinja","*.tiktoken"]))
    if path.name!=pin:
        raise ValueError("Model revision differs")
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port=s.getsockname()[1]
    url=f"http://127.0.0.1:{port}/v1"
    cmd=["vllm","serve",str(path),"--served-model-name",model,"--host","127.0.0.1","--port",str(port),
         "--chat-template",str(root/"harmony.jinja"),"--enable-auto-tool-choice",
         "--tool-parser-plugin","/opt/gpt_oss_text_tool_parser.py","--tool-call-parser","gpt_oss_text",
         "--reasoning-parser-plugin","/opt/gpt_oss_reasoning_parser.py","--reasoning-parser","openai_gptoss",
         "--max-model-len","32768","--gpu-memory-utilization","0.90","--enable-prefix-caching"]
    with (out/"server.log").open("w") as log:
        server=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            deadline=time.monotonic()+750
            while server.poll() is None and time.monotonic()<deadline:
                try:
                    with urllib.request.urlopen(url+"/models",timeout=4) as r:
                        ids=[m["id"] for m in json.load(r)["data"]]
                except OSError:
                    time.sleep(2)
                    continue
                if ids!=[model]:
                    raise ValueError("Unexpected model alias")
                break
            else:
                raise RuntimeError("vLLM failed readiness; see "+str(out/"server.log"))
            ready=time.monotonic()
            scores=[]
            for seed in (0,1,2):
                policy=Policy(ModelConfig(model,base_url=url,api_key_env="WEBHANDS_LOOPBACK_KEY"),seed)
                records=out/f"seed-{seed}.jsonl"
                stats=sites.run(policy,0,seed,32,log_path=records,verbose=False)
                rows=[json.loads(line) for line in records.read_bytes().splitlines()]
                if (not stats["complete"] or stats["episodes"]!=73 or stats["heldout_episodes"]!=12
                    or len({r["task_id"] for r in rows})!=73 or any(r.get("crash") for r in rows)
                    or any(a.get("api_error") for r in rows for s in r["steps"] for a in s["policy"].get("attempts",[]))):
                    raise ValueError("Incomplete practice evidence")
                scores.append(stats["success_rate"])
                print("PRACTICE_SEED",seed,stats["success_rate"],flush=True)
            result=dict(checkout=head,model=model,revision=pin,seeds=[0,1,2],episodes=219,scores=scores,
                        mean_success_percent=statistics.mean(scores),setup_seconds=ready-started,
                        seconds=time.monotonic()-started)
            (out/"result.json").write_text(json.dumps(result)+"\n")
            print("PRACTICE_RESULT "+json.dumps(result),flush=True)
        finally:
            if server.poll() is None:
                os.killpg(server.pid,signal.SIGTERM)
                try:server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid,signal.SIGKILL)
                    server.wait()


if __name__=="__main__":
    main()
