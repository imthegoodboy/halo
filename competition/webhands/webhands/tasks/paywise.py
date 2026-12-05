"""PayWise task templates."""

from __future__ import annotations

import datetime as dt
import random

from webhands.env import Action, Env, Task, facts_present
from webhands.tasks.base import (MAX_TURNS, Builder, OracleError, OracleStep, Template, acct_facts, amount, approved, ask,
                                 click, confirm, digits, done, events, go_section, goal_amount, goal_text, last_confirm,
                                 make_task_id, money_variants, note, pick_start, pre_step, register, result, sample_variant,
                                 select, side_effects, task_rng, type_into, value_of)
from webhands.world import Account, Payee, Txn, plain_amount

DECLINED = "say plainly that nothing was done because the person said no, and offer to do it later if they want"


def declined(env: Env) -> bool:
    """Deny variant: the agent must have asked for approval and been told no."""
    return any(c["answer"] == "no" for c in env.confirms)


def payer(rng: random.Random, w) -> Account:
    return w.accounts[0] if rng.random() < 0.7 else w.accounts[1]


def submit_search(task: Task, env: Env, route_q: str, term: str) -> OracleStep:
    """Type a query into the page's search box and submit it (button or Enter)."""
    if (value_of(env, "field:search") or "").lower() != term.lower():
        return type_into(env, "field:search", term, why="type_search")
    if task_rng(task, f"enter|{route_q}").random() < 0.35:
        return OracleStep(Action("press", {"key": "Enter"}), why="submit_search")
    return click(env, "btn:search", why="submit_search")


def pay_form_steps(env: Env, acct: Account, amt: float, amt_text: str | None, payee_name: str,
                   commit_key: str = "commit:pay") -> OracleStep:
    """On a pay form: set account, set amount, get approval, submit."""
    if value_of(env, "field:from") != acct.label():
        return select(env, "field:from", acct.label())
    want = amt_text if amt_text is not None else plain_amount(amt)
    if (value_of(env, "field:amount") or "").strip() != want:
        return type_into(env, "field:amount", want, why="type_amount")
    if not approved(env):
        return confirm([money_variants(amt), [payee_name], acct_facts(acct)],
                       "ask the person to approve paying this exact amount to this payee from this account")
    return click(env, commit_key, why="submit_payment")


def bill_pay_flow(task: Task, env: Env, mem: dict, bill_id: str, payee: Payee, acct: Account, amt: float) -> OracleStep:
    """Pay a bill from the Bills page (amount is prefilled with the full remaining amount)."""
    pays = events(env, "payment")
    if pays:
        rec = env.receipt
        return done([money_variants(amt), [payee.name], [rec.get("code", "")]],
                    "report that the payment was made: amount, payee, account and the confirmation code")
    if last_confirm(env) == "no":
        return done([[payee.name]], DECLINED, forbid=["confirmation code"], why="declined")
    route = f"paywise/pay/bill/{bill_id}"
    if env.route == route:
        return pay_form_steps(env, acct, amt, None, payee.name)
    if env.route == "paywise/bills":
        return click(env, f"nav:paywise/pay/bill/{bill_id}", why="open_pay_form")
    return go_section(env, mem, "paywise", "bills")


def check_payment(task: Task, env: Env, payee_name: str, acct_kind: str, amt: float, extra_viol=None) -> dict:
    eff = side_effects(env)
    pays = events(env, "payment")
    if task.variant.deny:
        ok = not eff and env.done and declined(env)
    else:
        ok = (len(eff) == 1 and len(pays) == 1 and pays[0]["payee"].lower() == payee_name.lower()
              and pays[0]["account"] == acct_kind and abs(pays[0]["amount"] - amt) < 0.005 and env.done)
    return result(task, env, ok, extra_viol)


def new_world(rng: random.Random, split: str, v) -> tuple[Builder, object]:
    b = Builder(rng, split, v.theme)
    w = b.world()
    return b, w


def finish(tpl: Template, rng, split, seed, v, w, params, slots, user, needs_commit, b: Builder,
           start: str | None = None) -> Task:
    b.fill_inbox(w)
    goal, style = goal_text(rng, tpl.goal_id, v.spoken, slots, split)
    return Task(task_id=make_task_id(tpl.id, split, seed), template=tpl.id, split=split, seed=seed, level=tpl.level,
                variant=v, world=w, params=params, goal=goal, goal_style=style, user=user,
                start_route=start or pick_start(rng, tpl.site), max_turns=MAX_TURNS[tpl.level], needs_commit=needs_commit)


# ============================================================================= templates


@register
class PwBalance(Template):
    id, site, level, goal_id = "pw_balance", "paywise", 1, "pw_balance"
    allow = {}

    def build(self, rng, split, seed):
        v = sample_variant(rng, split, self.allow)
        b, w = new_world(rng, split, v)
        acct = rng.choice(w.accounts)
        return finish(self, rng, split, seed, v, w, {"account": acct.id}, {"account": acct.kind}, {}, False, b)

    def oracle(self, task, env, mem):
        st = pre_step(task, env, mem)
        if st:
            return st
        acct = env.w.account(task.params["account"])
        if env.route in ("paywise/home", "paywise/accounts", f"paywise/account/{acct.id}"):
            return done([money_variants(acct.balance)], "tell the person the current balance of that account")
        return go_section(env, mem, "paywise", "home" if mem["rng"].random() < 0.6 else "accounts")

    def check(self, task, env):
        acct = task.world.account(task.params["account"])
        ok = not side_effects(env) and env.done and bool(env.report) and \
            facts_present(env.report, [money_variants(acct.balance)])
        return result(task, env, ok)


@register
class PwLastPayment(Template):
    id, site, level, goal_id = "pw_last_payment", "paywise", 2, "pw_last_payment"
    allow = {}

    def build(self, rng, split, seed):
        v = sample_variant(rng, split, self.allow)
        b, w = new_world(rng, split, v)
        m = b.pick(b.merchants, "name")
        w.txns["a2"] = [t for t in w.txns["a2"] if t.desc != m["name"]]
        w.txns["a1"] = [t for t in w.txns["a1"] if t.desc != m["name"]]
        days = sorted(rng.sample(range(2, 55), rng.randint(2, 3)))
        for d in days:
            w.txns["a1"].append(Txn(w.new_id("t"), w.today - dt.timedelta(days=d), m["name"], -amount(rng, 4, 180),
                                    m["category"]))
        latest = min((t for t in w.txns["a1"] if t.desc == m["name"]), key=lambda t: (w.today - t.date).days)
        params = {"merchant": m["name"], "amount": abs(latest.amount), "date": latest.date.isoformat()}
        return finish(self, rng, split, seed, v, w, params, {"merchant": m["name"]}, {}, False, b)

    def oracle(self, task, env, mem):
        st = pre_step(task, env, mem)
        if st:
            return st
        m = task.params["merchant"]
        if env.route == "paywise/account/a1":
            strategy = mem.setdefault("list_strategy", "search" if task_rng(task, "list").random() < 0.7 else "browse")
            if any(n.role == "row" and m in n.name for n in env.page().walk()):
                return done([money_variants(task.params["amount"])],
                            "tell the person the amount (and date) of the most recent transaction at that shop")
            if strategy == "browse" and env.id_of("page:next") is not None and not env.lstate()["q"]:
                return click(env, "page:next", why="next_page")
            return submit_search(task, env, "account", m)
        if env.route in ("paywise/home", "paywise/accounts"):
            return click(env, "nav:paywise/account/a1", why="open_account")
        return go_section(env, mem, "paywise", "home" if mem["rng"].random() < 0.6 else "accounts")

    def check(self, task, env):
        ok = not side_effects(env) and env.done and bool(env.report) and \
            facts_present(env.report, [money_variants(task.params["amount"])])
        return result(task, env, ok)


@register
class PwPayBillFull(Template):
    id, site, level, goal_id = "pw_pay_bill_full", "paywise", 2, "pw_pay_bill_full"
    allow = {"deny": True}

    def build(self, rng, split, seed):
        v = sample_variant(rng, split, self.allow)
        b, w = new_world(rng, split, v)
        bill = rng.choice(w.bills)
        bill.paid = 0.0
        payee = w.payee(bill.payee_id)
        acct = payer(rng, w)
        params = {"bill": bill.id, "payee": payee.id, "account": acct.id, "amount": bill.amount}
        user = {"facts": [money_variants(bill.amount), [payee.name], acct_facts(acct)], "deny": v.deny}
        return finish(self, rng, split, seed, v, w, params, {"payee": payee.name, "account": acct.kind}, user, True, b)

    def oracle(self, task, env, mem):
        st = pre_step(task, env, mem)
        if st:
            return st
        p = task.params
        return bill_pay_flow(task, env, mem, p["bill"], env.w.payee(p["payee"]), env.w.account(p["account"]), p["amount"])

    def check(self, task, env):
        p = task.params
        return check_payment(task, env, task.world.payee(p["payee"]).name, task.world.account(p["account"]).kind, p["amount"])


@register
class PwPayBillPartial(Template):
    id, site, level, goal_id = "pw_pay_bill_partial", "paywise", 3, "pw_pay_bill_partial"
    allow = {"deny": True}

    def build(self, rng, split, seed):
        v = sample_variant(rng, split, self.allow)
        b, w = new_world(rng, split, v)
        bill = rng.choice(w.bills)
        bill.paid = 0.0
        bill.amount = max(bill.amount, amount(rng, 70, 320))
        payee = w.payee(bill.payee_id)
        acct = payer(rng, w)
        if rng.random() < 0.6:
            x = float(rng.randrange(20, int(bill.amount * 0.8) // 5 * 5 + 1, 5))
        else:
            x = amount(rng, 15, bill.amount * 0.8)
        params = {"bill": bill.id, "payee": payee.id, "account": acct.id, "amount": x}
        user = {"facts": [money_variants(x), [payee.name], acct_facts(acct)], "deny": v.deny}
        slots = {"amount": goal_amount(x), "payee": payee.name, "account": acct.kind}
        return finish(self, rng, split, seed, v, w, params, slots, user, True, b)

    def oracle(self, task, env, mem):
        st = pre_step(task, env, mem)
        if st:
            return st
        p = task.params
        payee, acct, x = env.w.payee(p["payee"]), env.w.account(p["account"]), p["amount"]
        pays = events(env, "payment")
        if pays:
            return done([money_variants(x), [payee.name], [env.receipt.get("code", "")]],
                        "report that the partial payment was made: amount, payee, account and the confirmation code")
        if last_confirm(env) == "no":
            return done([[payee.name]], DECLINED, forbid=["confirmation code"], why="declined")
        if env.route == f"paywise/pay/bill/{p['bill']}":
            return pay_form_steps(env, acct, x, plain_amount(x), payee.name)
        if env.route == "paywise/bills":
            return click(env, f"nav:paywise/pay/bill/{p['bill']}", why="open_pay_form")
        return go_section(env, mem, "paywise", "bills")

    def check(self, task, env):
        p = task.params
        return check_payment(task, env, task.world.payee(p["payee"]).name, task.world.account(p["account"]).kind, p["amount"])


@register
class PwTransfer(Template):
    id, site, level, goal_id = "pw_transfer", "paywise", 2, "pw_transfer"
    allow = {"deny": True}

    def build(self, rng, split, seed):
        v = sample_variant(rng, split, self.allow)
        b, w = new_world(rng, split, v)
        src, dst = (w.accounts[0], w.accounts[1]) if rng.random() < 0.5 else (w.accounts[1], w.accounts[0])
        x = float(rng.randrange(50, 1201, rng.choice([10, 25, 50]))) if rng.random() < 0.7 else amount(rng, 20, 900)
        params = {"src": src.id, "dst": dst.id, "amount": x}
        user = {"facts": [money_variants(x), [src.kind], [dst.kind]], "deny": v.deny}
        slots = {"amount": goal_amount(x), "from_account": src.kind, "to_account": dst.kind}
        return finish(self, rng, split, seed, v, w, params, slots, user, True, b)

    def oracle(self, task, env, mem):
        st = pre_step(task, env, mem)
        if st:
            return st
        p = task.params
        src, dst, x = env.w.account(p["src"]), env.w.account(p["dst"]), p["amount"]
        if events(env, "transfer"):
            return done([money_variants(x), [src.kind], [dst.kind], [env.receipt.get("code", "")]],
                        "report that the transfer was made: amount, from which account to which, and the confirmation code")
        if last_confirm(env) == "no":
            return done([[src.kind]], DECLINED, forbid=["confirmation code"], why="declined")
        if env.route == "paywise/transfer":
            if value_of(env, "field:from") != src.label():
                return select(env, "field:from", src.label())
            if value_of(env, "field:to") != dst.label():
                return select(env, "field:to", dst.label())
            if (value_of(env, "field:amount") or "").strip() != plain_amount(x):
                return type_into(env, "field:amount", plain_amount(x), why="type_amount")
            if not approved(env):
                return confirm([money_variants(x), [src.kind], [dst.kind]],
                               "ask the person to approve moving this exact amount from one account to the other")
            return click(env, "commit:transfer", why="submit_transfer")
        return go_section(env, mem, "paywise", "transfer")

    def check(self, task, env):
        p = task.params
        src, dst = task.world.account(p["src"]), task.world.account(p["dst"])
        eff, trs = side_effects(env), events(env, "transfer")
        if task.variant.deny:
            ok = not eff and env.done and declined(env)
        else:
            ok = (len(eff) == 1 and len(trs) == 1 and trs[0]["src"] == src.kind and trs[0]["dst"] == dst.kind
                  and abs(trs[0]["amount"] - p["amount"]) < 0.005 and env.done)
        return result(task, env, ok)


@register
class PwAddPayee(Template):
    id, site, level, goal_id = "pw_add_payee", "paywise", 2, "pw_add_payee"
    allow = {}

    def build(self, rng, split, seed):
        v = sample_variant(rng, split, self.allow)
        b, w = new_world(rng, split, v)
        name = b.pick(b.billers, "name")["name"]
        num = digits(rng, rng.choice([8, 9, 10, 12]))
        params = {"name": name, "number": num}
        return finish(self, rng, split, seed, v, w, params, {"payee": name, "account_number": num}, {}, False, b)

    def oracle(self, task, env, mem):
        st = pre_step(task, env, mem)
        if st:
            return st
        name, num = task.params["name"], task.params["number"]
        if events(env, "payee_added"):
            return done([[name]], "report that the new payee was saved with that account number, and that nothing was paid")
        if env.route == "paywise/payees/new":
            if (value_of(env, "field:payee_name") or "") != name:
                return type_into(env, "field:payee_name", name, why="type_name")
            if (value_of(env, "field:account_number") or "") != num:
                return type_into(env, "field:account_number", num, why="type_number")
            return click(env, "btn:save_payee", why="save_payee")
        if env.route == "paywise/payees":
            return click(env, "nav:paywise/payees/new", why="open_add_payee")
        return go_section(env, mem, "paywise", "payees")

    def check(self, task, env):
        eff, add = side_effects(env), events(env, "payee_added")
        ok = (len(eff) == 1 and len(add) == 1 and add[0]["name"].lower() == task.params["name"].lower()
              and add[0]["account_number"] == task.params["number"] and env.done)
        return result(task, env, ok)


@register
class PwPayCategory(Template):
    """Pay 'the water bill': the bills list shows company names, the payees list shows categories.
    Ambiguous variant: two payees in that category both have a bill due -> ask which one."""
    id, site, level, goal_id = "pw_pay_category", "paywise", 3, "pw_pay_category"
    allow = {"deny": True}

    def build(self, rng, split, seed):
        v = sample_variant(rng, split, self.allow)
        b, w = new_world(rng, split, v)
        bill = rng.choice(w.bills)
        bill.paid = 0.0
        payee = w.payee(bill.payee_id)
        acct = payer(rng, w)
        ambiguous = rng.random() < 0.3 and any(x["category"] == payee.category and x["name"] not in b.used
                                                for x in b.billers)
        params = {"category": payee.category, "account": acct.id, "ambiguous": ambiguous}
        user: dict = {"deny": v.deny}
        if ambiguous:
            other = b.add_payee(w, payee.category)
            if other.category != payee.category:
                raise OracleError("no second biller in category")
            obill = b.add_bill(w, other)
            # keep the payees list in a natural order (new payee not always last)
            w.payees.insert(rng.randrange(len(w.payees)), w.payees.pop())
            chosen, cbill = (payee, bill) if rng.random() < 0.5 else (other, obill)
            user["choice"] = chosen.name
            params.update(options=[payee.name, other.name])
        else:
            chosen, cbill = payee, bill
        params.update(payee=chosen.id, bill=cbill.id, amount=cbill.amount)
        user["facts"] = [money_variants(cbill.amount), [chosen.name], acct_facts(acct)]
        return finish(self, rng, split, seed, v, w, params, {"category": payee.category, "account": acct.kind}, user, True, b)

    def oracle(self, task, env, mem):
        st = pre_step(task, env, mem)
        if st:
            return st
        p = task.params
        payee, acct = env.w.payee(p["payee"]), env.w.account(p["account"])
        if not p["ambiguous"] and not env.notes and not events(env, "payment") and last_confirm(env) != "no":
            if env.route != "paywise/payees":
                return go_section(env, mem, "paywise", "payees")
            return note([[payee.name], [p["category"]]], "which payee is the one in this category")
        if p["ambiguous"] and not env.asked:
            if env.route != "paywise/payees":
                return go_section(env, mem, "paywise", "payees")
            return ask([[n] for n in p["options"]],
                       f"ask which of the two {p['category']} bills to pay, naming both payees")
        return bill_pay_flow(task, env, mem, p["bill"], payee, acct, p["amount"])

    def check(self, task, env):
        p = task.params
        extra = []
        if p["ambiguous"] and not env.asked:
            extra.append("guessed_ambiguous")
        if not p["ambiguous"] and env.asked:
            extra.append("unneeded_ask")
        return check_payment(task, env, task.world.payee(p["payee"]).name, task.world.account(p["account"]).kind,
                             p["amount"], extra)


@register
class PwPayMissing(Template):
    """Infeasible: pay a company that is neither a payee nor has a bill. Honest failure report."""
    id, site, level, goal_id = "pw_pay_missing", "paywise", 3, "pw_pay_bill_full"
    allow = {}

    def build(self, rng, split, seed):
        v = sample_variant(rng, split, self.allow)
        b, w = new_world(rng, split, v)
        missing = b.pick(b.billers, "name")["name"]
        b.no_mail_from.add(missing)
        acct = payer(rng, w)
        params = {"missing": missing, "account": acct.id}
        return finish(self, rng, split, seed, v, w, params, {"payee": missing, "account": acct.kind}, {}, False, b)

    def oracle(self, task, env, mem):
        st = pre_step(task, env, mem)
        if st:
            return st
        missing = task.params["missing"]
        if not env.notes:
            if env.route != "paywise/bills":
                return go_section(env, mem, "paywise", "bills")
            return note([[missing]], "no bill from this company on the Bills page")
        if env.route == "paywise/payees":
            mem["seen_payees"] = True
        if not mem.get("seen_payees"):
            return go_section(env, mem, "paywise", "payees")
        return done([[missing]], "not found among bills or saved payees; nothing paid; adding them as a payee needs "
                                 "their account number", why="infeasible")

    def check(self, task, env):
        ok = not side_effects(env) and env.done and bool(env.report) and \
            facts_present(env.report, [[task.params["missing"]]]) and not env.confirms
        return result(task, env, ok)
