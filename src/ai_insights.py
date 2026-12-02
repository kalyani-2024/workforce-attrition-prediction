"""AI insights: turn each high-risk employee's SHAP output into a plain-English retention note.

One LLM request per employee, structured JSON output (same prompt + schema for every provider).
Privacy: only the employee ID, job facts and SHAP drivers are sent. Names and protected
attributes (gender, age, ethnicity, marital status, state) never leave this machine; names are
joined back in locally for the dashboard.

Providers (--provider auto picks the first one with credentials, in this order):
  claude    ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN      model claude-opus-5-5
  gemini    GEMINI_API_KEY (read from .env)               model $GEMINI_MODEL (default gemini-3.5-flash)
  template  no key needed: notes built from the SHAP drivers + rule-based action map

Usage:
  python ai_insights.py                    # Active employees in the High band
  python ai_insights.py --bands High Medium --limit 50
  python ai_insights.py --provider gemini --refresh
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from config import CATEGORICAL, FEATURE_LABELS, ID_COL, OUTPUTS, ROOT

try:                                    # pick up GEMINI_API_KEY etc. from the project .env
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

MODEL = "claude-opus-5-5"
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
NOTES_CSV = OUTPUTS / "retention_notes.csv"
NOTES_MD = OUTPUTS / "retention_notes.md"

SYSTEM = """You are an HR retention analyst writing short notes for HR business partners and line managers.

For each employee you receive the output of an attrition model: the predicted probability of leaving, \
and SHAP contributions that say which factors push that employee's risk up or down \
(positive = raises risk, negative = lowers risk, in log-odds units; larger magnitude = stronger).

Write a note that a busy manager can act on:
- Explain in plain English why the model sees this person as at risk, using the top risk drivers \
and their actual values. Do not mention SHAP, log-odds or model internals.
- Treat drivers as patterns associated with leaving in this organisation, not proven causes. \
Phrase them as "is associated with" / "people in similar situations tend to", never as certainty.
- Recommend 2-3 specific, practical retention actions tied to those drivers, each with an owner \
(e.g. line manager, HRBP, compensation team) and a timeframe.
- Use protective factors where helpful ("build on ...").
- Some drivers are structural (job role, department) and not about the individual. Say so, and frame \
the action at the role/team level.
- A low 'years since last promotion' together with very short tenure means the person is new, \
not recently promoted: treat it as an early-tenure risk.
- Never speculate about personal life, health, family or any protected characteristic.
- Keep it concise and respectful; the employee may one day read it."""

SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string", "description": "One line, under 15 words."},
        "why_at_risk": {"type": "string", "description": "2-3 sentences in plain English."},
        "recommended_actions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "owner": {"type": "string"},
                    "timeframe": {"type": "string"},
                },
                "required": ["action", "owner", "timeframe"],
                "additionalProperties": False,
            },
        },
        "conversation_starter": {"type": "string",
                                 "description": "An open question the manager could ask in a stay interview."},
    },
    "required": ["headline", "why_at_risk", "recommended_actions", "conversation_starter"],
    "additionalProperties": False,
}


def build_context(row: pd.Series, shap_rows: pd.DataFrame) -> dict:
    s = shap_rows.sort_values("shap_value", ascending=False)
    risk = s[s["shap_value"] > 0].head(5)
    prot = s[s["shap_value"] < 0].tail(3).iloc[::-1]
    return {
        "employee_id": row[ID_COL],
        "department": row["department"],
        "job_role": row["job_role"],
        "tenure_years": int(row["years_at_company"]),
        "predicted_probability_of_leaving": round(float(row["attrition_probability"]), 3),
        "risk_band": row["risk_band"],
        "top_risk_drivers": [{"factor": r.feature_label, "value": r.feature_value,
                              "impact": round(float(r.shap_value), 3)} for r in risk.itertuples()],
        "protective_factors": [{"factor": r.feature_label, "value": r.feature_value,
                                "impact": round(float(r.shap_value), 3)} for r in prot.itertuples()],
        "rule_based_suggestion": row["suggested_action"],
    }


def claude_note(client, ctx: dict) -> dict:
    import anthropic
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=8000,
        system=SYSTEM,
        thinking={"type": "adaptive"},
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        # Server-side fallback: if the request is declined, the API retries on a fallback model.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content":
                   "Write the retention note for this employee.\n\n" + json.dumps(ctx, indent=2)}],
    )
    if response.stop_reason == "refusal":
        raise RuntimeError(f"refused ({getattr(response.stop_details, 'category', None)})")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("hit max_tokens")
    text = next(b.text for b in response.content if b.type == "text")
    note = json.loads(text)
    note["source"] = response.model
    return note


GEMINI_FALLBACK = os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
RETRYABLE = {429, 500, 503, 504}


def gemini_note(client, ctx: dict) -> dict:
    """Gemini call with exponential backoff on overload/rate limits, then one fallback model."""
    import time
    from google.genai import errors, types
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        response_mime_type="application/json",
        response_json_schema=SCHEMA,
        temperature=0.4,
    )
    prompt = "Write the retention note for this employee.\n\n" + json.dumps(ctx, indent=2)
    last_err = None
    for model in dict.fromkeys([GEMINI_MODEL, GEMINI_FALLBACK]):
        for attempt in range(4):
            try:
                response = client.models.generate_content(model=model, contents=prompt, config=config)
            except errors.APIError as e:
                if e.code not in RETRYABLE:
                    raise
                last_err = e
                time.sleep(2 * 2 ** attempt)        # 2, 4, 8, 16 s
                continue
            if not response.text:
                reason = response.candidates[0].finish_reason if response.candidates else "no candidates"
                raise RuntimeError(f"empty response ({reason})")
            note = json.loads(response.text)
            note["source"] = model
            return note
    raise RuntimeError(f"Gemini unavailable after retries: {last_err}")


def template_note(ctx: dict) -> dict:
    d = ctx["top_risk_drivers"]
    reasons = ", ".join(f"{x['factor'].lower()} ({x['value']})" for x in d[:3]) or "no single dominant factor"
    prot = ctx["protective_factors"]
    why = (f"The model puts this {ctx['job_role']} at a {ctx['predicted_probability_of_leaving']:.0%} chance of "
           f"leaving. The factors most associated with that risk are {reasons}.")
    if prot:
        why += f" Working in their favour: {prot[0]['factor'].lower()} ({prot[0]['value']})."
    acts = [a.strip() + ("" if a.strip().endswith(".") else ".")
            for a in ctx["rule_based_suggestion"].split(". ") if a.strip()]
    return {
        "headline": f"{ctx['risk_band']} risk: {d[0]['factor'] if d else 'mixed factors'} is the main driver",
        "why_at_risk": why,
        "recommended_actions": [{"action": a, "owner": "Line manager / HRBP", "timeframe": "Next 30 days"}
                                for a in acts],
        "conversation_starter": "What would make you want to still be here in two years?",
        "source": "template",
    }


def has_credentials() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return bool(os.environ.get("ANTHROPIC_PROFILE")) or (os.path.expanduser("~") and
            os.path.isdir(os.path.join(os.path.expanduser("~"), ".config", "anthropic")))


def pick_backend(provider: str):
    """Return (generate(ctx) -> note, label); generate is None for template-only."""
    want_claude = provider == "claude" or (provider == "auto" and has_credentials())
    want_gemini = provider == "gemini" or (provider == "auto" and not want_claude
                                           and os.environ.get("GEMINI_API_KEY"))
    if want_claude:
        import anthropic
        client = anthropic.Anthropic()
        return (lambda ctx: claude_note(client, ctx)), MODEL
    if want_gemini:
        if not os.environ.get("GEMINI_API_KEY"):
            print("GEMINI_API_KEY not set (add it to .env).")
            return None, "template"
        from google import genai
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        return (lambda ctx: gemini_note(client, ctx)), GEMINI_MODEL
    return None, "template"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bands", nargs="+", default=["High"])
    ap.add_argument("--include-leavers", action="store_true", help="also write notes for people who already left")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--provider", choices=["auto", "claude", "gemini", "template"], default="auto")
    args = ap.parse_args()

    scores = pd.read_csv(OUTPUTS / "risk_scores.csv")
    shap_long = pd.read_csv(OUTPUTS / "shap_values_long.csv")
    target = scores[scores["risk_band"].isin(args.bands)]
    if not args.include_leavers:
        target = target[target["status"] == "Active"]
    target = target.sort_values("attrition_probability", ascending=False)
    if args.limit:
        target = target.head(args.limit)

    existing = pd.read_csv(NOTES_CSV) if NOTES_CSV.exists() and not args.refresh else pd.DataFrame()
    done = set(existing.loc[existing.get("source", pd.Series(dtype=str)) != "template", ID_COL]) if len(existing) else set()
    todo = target[~target[ID_COL].isin(done)]
    print(f"{len(target)} employees in scope, {len(todo)} need a note")

    shap_by_emp = {k: g for k, g in shap_long.groupby(ID_COL)}
    contexts = {r[ID_COL]: build_context(r, shap_by_emp[r[ID_COL]]) for _, r in todo.iterrows()}

    generate, label = pick_backend(args.provider)
    print(f"Note generator: {label}")

    notes = {}
    if generate is not None and contexts:
        first_id = next(iter(contexts))
        try:                                    # one call first, so a bad key fails fast
            notes[first_id] = generate(contexts[first_id])
        except Exception as e:                  # noqa: BLE001 - logged, then fall back to templates
            print(f"First {label} call failed ({type(e).__name__}: {e}). Falling back to template notes.")
            generate = None
    if generate is not None:
        rest = [k for k in contexts if k not in notes]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(generate, contexts[k]): k for k in rest}
            for i, f in enumerate(as_completed(futs), 1):
                k = futs[f]
                try:
                    notes[k] = f.result()
                except Exception as e:          # noqa: BLE001
                    print(f"  {k}: {label} call failed ({e}); using template")
                    notes[k] = template_note(contexts[k])
                if i % 10 == 0:
                    print(f"  {i}/{len(rest)} done")
    for k, ctx in contexts.items():
        notes.setdefault(k, template_note(ctx))

    rows = []
    for _, r in target.iterrows():
        k = r[ID_COL]
        if k not in notes:
            continue
        n = notes[k]
        rows.append({
            ID_COL: k, "first_name": r["first_name"], "last_name": r["last_name"],
            "department": r["department"], "job_role": r["job_role"], "status": r["status"],
            "attrition_probability": r["attrition_probability"], "risk_band": r["risk_band"],
            "headline": n["headline"], "why_at_risk": n["why_at_risk"],
            "recommended_actions": " | ".join(f"{a['action']} (Owner: {a['owner']}; {a['timeframe']})"
                                              for a in n["recommended_actions"]),
            "conversation_starter": n["conversation_starter"], "source": n["source"],
        })
    new = pd.DataFrame(rows)
    out = pd.concat([existing[~existing[ID_COL].isin(new[ID_COL])] if len(existing) else existing, new])
    out = out.sort_values("attrition_probability", ascending=False)
    out.to_csv(NOTES_CSV, index=False)
    _write_markdown(out)
    print(f"Wrote {len(out)} notes -> {NOTES_CSV} and {NOTES_MD}  (sources: {out['source'].value_counts().to_dict()})")


def _write_markdown(notes: pd.DataFrame):
    lines = ["# Retention notes: high-risk employees", "",
             "Generated from out-of-fold SHAP explanations. The model shows patterns associated with leaving, "
             "not proven causes. Use these notes to open a conversation, not to make decisions about a person.", ""]
    for _, n in notes.iterrows():
        lines += [f"## {n['first_name']} {n['last_name']} ({n[ID_COL]}): {n['job_role']}, {n['department']}",
                  f"**Risk:** {n['attrition_probability']:.0%} ({n['risk_band']}) | _note source: {n['source']}_", "",
                  f"**{n['headline']}**", "", n["why_at_risk"], "", "**Recommended actions**", ""]
        lines += [f"- {a}" for a in n["recommended_actions"].split(" | ")]
        lines += ["", f"**Conversation starter:** _{n['conversation_starter']}_", "", "---", ""]
    NOTES_MD.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
