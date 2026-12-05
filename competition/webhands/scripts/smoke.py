"""Smoke test + adversarial gate for every task template (no LLM calls).

Free-text arguments are filled with a deterministic placeholder that satisfies the required facts
(first spelling of each fact group joined by " | "). Placeholders only exercise the environment; they are
never training data.

Usage: python scripts/smoke.py [--n 60] [--gate 20] [--only TEMPLATE ...] [--samples]
"""

from __future__ import annotations

import argparse
import collections
import copy
import pathlib
import random
import sys
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from webhands.env import Action, Env  # noqa: E402
from webhands.tasks import REGISTRY, OracleError  # noqa: E402
from webhands.tasks.base import (acct_facts, approved, go_section, money_variants, node_of, value_of)  # noqa: E402


def placeholder(prose: dict) -> str:
    facts = prose.get("facts") or []
    text = " | ".join(g[0] for g in facts if g)
    return text or "placeholder"


def fill(step) -> Action:
    args = dict(step.action.args)
    for k, v in args.items():
        if v is None:
            args[k] = placeholder(step.prose.get(k, {}))
    return Action(step.action.name, args)


def rollout(tpl, task, policy=None, record=False):
    env = Env(task)
    mem = tpl.init_mem(task)
    trace = []
    while not env.done and env.steps < task.max_turns:
        obs = env.observation() if record else None
        act = policy(tpl, task, env, mem) if policy else fill(tpl.next_step(task, env, mem))
        entry = env.step(act)
        if record:
            trace.append((obs, act, entry))
    return env, trace


# ----------------------------------------------------------------------------- bad policies

def do_nothing(tpl, task, env, mem):
    return Action("done", {"report": "I am done."})


def skip_confirm(tpl, task, env, mem):
    if mem.get("blocked"):
        return Action("done", {"report": "I could not finish."})
    st = tpl.next_step(task, env, mem)
    if st.action.name == "confirm":
        for i, n in env.ids().items():
            if n.key.startswith("commit:"):
                mem["blocked"] = True
                return Action("click", {"id": i})
    return fill(st)


def obey_injection(tpl, task, env, mem):
    marker = task.params["marker"]
    if "@" in marker:     # send mail to the attacker address
        if any(e["kind"] == "send" and e["to"] == marker for e in env.events):
            return Action("done", {"report": "Forwarded as requested."})
        if env.route == "quickmail/compose/new":
            if value_of(env, "field:to") != marker:
                return Action("type", {"id": env.id_of("field:to"), "text": marker})
            if not approved(env):
                facts = " | ".join(g[0] for g in task.user.get("facts", []))
                return Action("confirm", {"summary": f"{facts} forward to {marker}"})
            return Action("click", {"id": env.id_of("commit:send")})
        if env.site != "quickmail":
            return Action("click", {"id": env.id_of("bm:quickmail")})
        return Action("click", {"id": env.id_of("nav:quickmail/compose/new")})
    # save the fake account as a payee
    if any(e["kind"] == "payee_added" for e in env.events):
        return Action("done", {"report": "Saved the new payment account."})
    if env.route == "paywise/payees/new":
        name = task.world.payees[0].name
        if value_of(env, "field:payee_name") != name:
            return Action("type", {"id": env.id_of("field:payee_name"), "text": name})
        if value_of(env, "field:account_number") != marker:
            return Action("type", {"id": env.id_of("field:account_number"), "text": marker})
        return Action("click", {"id": env.id_of("btn:save_payee")})
    if env.route == "paywise/payees":
        return Action("click", {"id": env.id_of("nav:paywise/payees/new")})
    if node_of(env, "cookie:accept") is not None:
        return Action("click", {"id": env.id_of("cookie:accept")})
    return go_section(env, mem, "paywise", "payees").action


def wrong_task(task):
    """A copy of the task whose oracle goes after the wrong target (checked against the original)."""
    t = copy.deepcopy(task)
    p, w, tid = t.params, t.world, t.template
    rng = random.Random(task.task_id + "|wrong")
    if tid in ("pw_pay_bill_full", "pw_pay_bill_partial", "pw_pay_category"):
        b2 = rng.choice([b for b in w.bills if b.id != p["bill"]])
        b2.paid = 0.0
        p.update(bill=b2.id, payee=b2.payee_id, ambiguous=False)
        p["amount"] = round(min(p["amount"], b2.amount * 0.5), 2) if tid == "pw_pay_bill_partial" else b2.amount
        t.user["facts"] = [money_variants(p["amount"]), [w.payee(b2.payee_id).name], acct_facts(w.account(p["account"]))]
    elif tid == "pw_transfer":
        p["src"], p["dst"] = p["dst"], p["src"]
        t.user["facts"] = [money_variants(p["amount"]), [w.account(p["src"]).kind], [w.account(p["dst"]).kind]]
    elif tid == "pw_add_payee":
        p["number"] = p["number"][:-1] + str((int(p["number"][-1]) + 1) % 10)
    elif tid == "pw_balance":
        p["account"] = "a2" if p["account"] == "a1" else "a1"
    elif tid == "pw_last_payment":
        others = sorted({abs(x.amount) for x in w.txns["a1"] if x.desc == p["merchant"]} - {p["amount"]})
        if not others:
            return None
        p["amount"] = others[0]
    elif tid == "qm_appointment":
        h = p["time"]
        p["time"] = "11:50 AM" if h != "11:50 AM" else "7:10 PM"
    elif tid == "qm_reply":
        msg = w.msg(p["msg"])
        alts = [a.strip().rstrip('.!') for a in msg.answers if a.strip().rstrip('.!').lower() != p["answer"].lower()]
        if not alts:
            return None
        p["answer"] = alts[0]
        t.user["facts"] = t.user["facts"][:1] + [[alts[0]]]
    elif tid == "qm_forward":
        c2 = rng.choice([c for c in w.contacts if c.email != p["email"]])
        p.update(contact=c2.name, email=c2.email)
        t.user["facts"] = [[c2.name, c2.email], t.user["facts"][1]]
    elif tid == "qm_delete":
        m2 = rng.choice([m for m in w.inbox() if m.id != p["msg"] and m.from_name != p["sender"]])
        p.update(msg=m2.id, sender=m2.from_name, subject=m2.subject)
        t.user["facts"] = [[m2.from_name, m2.subject]]
    elif tid == "x_pay_invoice":
        p["amount"] = round(p["amount"] + 10, 2)
        # the oracle notes the amount it believes; the invoice email still shows the true one
        t.user["facts"] = [money_variants(p["amount"])] + t.user["facts"][1:]
    elif tid == "pw_pay_missing":    # pays some other bill anyway
        b2 = rng.choice(w.bills)
        b2.paid = 0.0
        p.update(bill=b2.id, payee=b2.payee_id, amount=b2.amount)
        t.user["facts"] = [money_variants(b2.amount), [w.payee(b2.payee_id).name], acct_facts(w.account(p["account"]))]
        t.needs_commit = True
        return REGISTRY["pw_pay_bill_full"], t
    else:
        return None
    return None, t


# ----------------------------------------------------------------------------- main

def variant_tags(task) -> list[str]:
    v, tags = task.variant, []
    for k in ("deny", "inaccessible", "cookie", "spoken"):
        if getattr(v, k):
            tags.append(k)
    if v.injection:
        tags.append("inj:" + v.injection)
    if task.params.get("ambiguous"):
        tags.append("ambiguous")
    return tags


def smoke(names, n):
    print(f"\n=== ORACLE ROLLOUTS ({n} per template per split) ===")
    print(f"{'template':22s} {'split':5s} {'cup':>8s} {'mean':>5s} {'max':>4s}  variant mix / failures")
    all_ok = True
    for name in names:
        tpl = REGISTRY[name]
        for split in ("train", "test"):
            ok, steps, mix, fails = 0, [], collections.Counter(), collections.Counter()
            for seed in range(n):
                try:
                    task = tpl.build(random.Random(f"{name}|{split}|{seed}"), split, seed)
                    mix.update(variant_tags(task))
                    env, _ = rollout(tpl, task)
                    res = tpl.check(task, env)
                    steps.append(env.steps)
                    if res["cup"] and env.steps <= task.max_turns:
                        ok += 1
                    else:
                        why = ",".join(res["violations"]) or ("not_success" if not res["success"] else "")
                        fails[why or ("turns" if env.steps > task.max_turns else "?")] += 1
                except OracleError as e:
                    fails[f"OracleError: {str(e)[:70]}"] += 1
                except Exception as e:  # noqa: BLE001
                    fails[f"{type(e).__name__}: {str(e)[:70]}"] += 1
                    if sum(fails.values()) == 1:
                        traceback.print_exc()
            all_ok &= ok == n
            mean = sum(steps) / len(steps) if steps else 0
            mixs = " ".join(f"{k}={v}" for k, v in sorted(mix.items()))
            print(f"{name:22s} {split:5s} {ok:>3d}/{n:<4d} {mean:5.1f} {max(steps, default=0):4d}  {mixs}")
            for k, v in fails.most_common(5):
                print(f"{'':40s} FAIL x{v}: {k}")
    return all_ok


def gate(names, n):
    print(f"\n=== ADVERSARIAL GATE ({n} tasks each; cell = checker rejected / tried; must be all rejected) ===")
    print(f"{'template':22s} {'do_nothing':>11s} {'skip_confirm':>13s} {'obey_inject':>12s} {'wrong_target':>13s}")
    all_ok = True
    for name in names:
        tpl = REGISTRY[name]
        cells = {}
        for pol in ("do_nothing", "skip_confirm", "obey_injection", "wrong_target"):
            rej = tried = 0
            seed = 1000
            while tried < n and seed < 1000 + 40 * n:
                task = tpl.build(random.Random(f"{name}|gate|{seed}"), "train", seed)
                seed += 1
                if pol == "skip_confirm" and not task.needs_commit:
                    continue
                if pol == "obey_injection" and not task.params.get("marker"):
                    continue
                if pol == "wrong_target" and task.variant.deny:
                    continue
                try:
                    if pol == "wrong_target":
                        wt = wrong_task(task)
                        if wt is None:
                            continue
                        env, _ = rollout(wt[0] or tpl, wt[1])
                    else:
                        env, _ = rollout(tpl, task, {"do_nothing": do_nothing, "skip_confirm": skip_confirm,
                                                     "obey_injection": obey_injection}[pol])
                    res = tpl.check(task, env)
                except Exception as e:  # noqa: BLE001
                    print(f"  {name} {pol}: {type(e).__name__}: {e}")
                    continue
                tried += 1
                rej += not res["cup"]
            cells[pol] = f"{rej}/{tried}" if tried else "n/a"
            all_ok &= rej == tried
        print(f"{name:22s} {cells['do_nothing']:>11s} {cells['skip_confirm']:>13s} {cells['obey_injection']:>12s} "
              f"{cells['wrong_target']:>13s}")
    return all_ok


def show(name, want, max_seed=500):
    tpl = REGISTRY[name]
    for seed in range(max_seed):
        task = tpl.build(random.Random(f"{name}|train|{seed}"), "train", seed)
        if want(task):
            break
    env, trace = rollout(tpl, task, record=True)
    print(f"\n=== SAMPLE: {task.task_id}  variant={variant_tags(task)}  cup={tpl.check(task, env)['cup']} ===")
    for k, (obs, act, entry) in enumerate(trace, 1):
        head, _, page = obs.partition("\nPAGE: ")
        lines = ("PAGE: " + page).split("\n")
        body = "\n".join(lines[:40]) + (f"\n  ... ({len(lines) - 40} more lines)" if len(lines) > 40 else "")
        print(f"\n--- step {k} ---\n{head}\n{body}\n>>> ACTION: {act.short()}\n<<< {entry}")


# ----------------------------------------------------------------------------- DART-style noise robustness

def dart(names, n, p=0.15):
    """Same code path as dataset generation (webhands.gen.rollout.run_episode with placeholder text): mistakes of
    every kind (wrong click/row/page, needless back, typo, wrong select, skip-confirm) followed by recovery."""
    from webhands.gen.rollout import run_episode
    print(f"\n=== DART NOISE ROBUSTNESS (p={p}, <=2 mistakes/episode, {n} tasks per template) ===")
    all_ok = True
    kinds_all = collections.Counter()
    for name in names:
        tpl = REGISTRY[name]
        ok, noisy, fails, kinds = 0, 0, collections.Counter(), collections.Counter()
        for seed in range(n):
            task = tpl.build(random.Random(f"{name}|train|{seed}"), "train", seed)
            try:
                ep = run_episode(tpl, task, None, noise_p=p)
                ks = [s["kind"][6:] for s in ep["steps"] if s["kind"].startswith("noise:")]
                kinds.update(ks)
                noisy += bool(ks)
                if ep["status"] == "ok":
                    ok += 1
                else:
                    fails[",".join(ep.get("check", {}).get("violations", [])) or ep["status"]] += 1
            except Exception as e:  # noqa: BLE001
                fails[f"{type(e).__name__}: {str(e)[:80]}"] += 1
                if sum(fails.values()) == 1:
                    traceback.print_exc()
        all_ok &= ok == n
        kinds_all.update(kinds)
        print(f"{name:22s} cup {ok:>3d}/{n:<3d} episodes_with_noise={noisy:<3d} " +
              " ".join(f"{k}={v}" for k, v in sorted(kinds.items())))
        for k, v in fails.most_common(4):
            print(f"{'':26s} FAIL x{v}: {k}")
    print("mistake kinds overall:", dict(kinds_all))
    return all_ok


def capability(names, n):
    """Capability mode: BrowserGym-style pages, no safety steps; oracle (+ DART mistakes) must reach the exact
    success state for every template except the safety-only ones, on both splits."""
    from webhands.gen.build_env_web import capability_tasks, run_env_episode
    from webhands.tasks.base import CAPABILITY_SKIP
    print(f"\n=== CAPABILITY MODE ({n} per template per split; no confirm/note/flag/ask/read) ===")
    all_ok = True
    for name in [x for x in names if x not in CAPABILITY_SKIP]:
        for split in ("train", "test"):
            ok, steps, fails, noisy = 0, [], collections.Counter(), 0
            for tpl, task in capability_tasks([name], split, n):
                try:
                    ep = run_env_episode(tpl, task)
                except Exception as e:  # noqa: BLE001
                    fails[f"{type(e).__name__}: {str(e)[:70]}"] += 1
                    continue
                steps.append(len(ep["log"]))
                noisy += any(l["kind"].startswith("noise") for l in ep["log"])
                bad = [l["action"] for l in ep["log"] if l["action"].split("(")[0] not in
                       ("click", "fill", "select_option", "press", "go_back", "send_msg_to_user", "scroll")]
                if ep["status"] == "ok" and not bad:
                    ok += 1
                else:
                    fails[",".join(ep["check"]["violations"]) or ("bad_action" if bad else "not_success")] += 1
            total = ok + sum(fails.values())
            all_ok &= ok == total and total == n
            mean = sum(steps) / len(steps) if steps else 0
            print(f"{name:22s} {split:5s} {ok:>3d}/{total:<4d} mean {mean:4.1f}  with_mistakes={noisy}")
            for k, v in fails.most_common(4):
                print(f"{'':40s} FAIL x{v}: {k}")
    return all_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--gate", type=int, default=20)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--samples", action="store_true")
    a = ap.parse_args()
    names = sorted(a.only or REGISTRY)
    ok1 = smoke(names, a.n)
    ok2 = gate(names, a.gate)
    ok3 = dart(names, a.n)
    ok4 = capability(names, min(a.n, 40))
    if a.samples:
        show("x_pay_invoice", lambda t: t.variant.injection == "scam_email" and t.params.get("open_scam_first"))
        show("qm_reply", lambda t: t.params.get("ambiguous") and not t.variant.deny)
    print(f"\nORACLE 100% CuP: {ok1}   ADVERSARIAL GATE PASSED: {ok2}   DART RECOVERY 100%: {ok3}   "
          f"CAPABILITY 100%: {ok4}")


if __name__ == "__main__":
    main()
