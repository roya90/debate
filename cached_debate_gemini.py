"""
Cached Debate (Google Gemini) — debater-pair + judge over ONE shared explicit cache.

WHAT THIS DEMONSTRATES
----------------------
Three agents (PRO debater, CON debater, JUDGE) all reason over the SAME document — the
~13k-word Regency chronicle in `a_season_at_wychmoor.md`. Instead of each agent paying full
input-token price to read that chronicle on every turn, the chronicle is written to a Gemini
*explicit context cache* exactly ONCE, and then every agent call references that one cache by
name and pays only the reduced "cached" rate (~10% of input) for those tokens.

The chronicle is an ORIGINAL work invented for this demo — it exists in no training set — so
the agents cannot answer from prior knowledge. Every claim must be grounded in the text, which
also lets the JUDGE catch fabricated "facts" (a wrong date, an invented letter, a misquote).

HOW THIS DIFFERS FROM THE ANTHROPIC VERSION (read this)
-------------------------------------------------------
1. Named cache, not a prefix breakpoint. Anthropic marks a `cache_control` breakpoint and the
   cache is matched as a prefix. Gemini's explicit cache is a first-class object you CREATE
   (`client.caches.create`) and then reference by `cache.name`. That actually fits "one source
   shared by three agents" more cleanly: create once, point all three at the same name.

2. No sequential-first-write constraint. Anthropic's cache only becomes readable after the
   first response starts, so its agents had to run serially to share the cache. Here the cache
   exists the moment `caches.create` returns, so the three agents could even run in parallel.
   We still run them serially, but only because a debate is inherently serial (each turn needs
   the previous turns) — not because of caching.

3. One model for all three agents. A Gemini explicit cache is tied to the model it was created
   with. For all three agents to share ONE cache, they must use the SAME model — so unlike the
   Anthropic script (which used a stronger judge model), MODEL below is single. Using a
   different judge model would require creating a SECOND cache for that model (extra creation +
   storage cost); see the note near JUDGE.

4. Storage is billed by time. Anthropic charges a one-time write premium then cheap reads, no
   time component. Gemini explicit caching also gives the cheap reads, but additionally charges
   an hourly STORAGE fee for as long as the cache lives. So we use a short TTL and delete the
   cache in a `finally` block. The ledger below accounts for creation + storage so the
   economics are honest. (For a large doc read across several calls, explicit caching still
   wins comfortably; it's tiny contexts / few reads where storage can make it not worth it.)

RUN
---
    pip install google-genai
    export GEMINI_API_KEY=...              # or GOOGLE_API_KEY
    python cached_debate_gemini.py

Explicit caching needs a minimum cacheable size (~1,024 tokens Flash / ~2,048 Pro); the
chronicle is ~17k tokens, far above it. If you swap in a tiny document and creation fails,
that's why.
"""

from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass, field

from google import genai
from google.genai import types

# ======================================================================================
# CONFIG
# ======================================================================================
# Gemini model IDs move fast — verify the current one at https://ai.google.dev/gemini-api/docs/models
# (as of this writing the freshest docs use "gemini-3.6-flash"). ONE model for all three agents
# so they share a single cache (see difference #3 above).
MODEL           = "gemini-3.6-flash"
REBUTTAL_ROUNDS = 2
MAX_TOKENS      = 1200
CACHE_TTL       = "900s"      # 15 min — long enough for the burst; we delete it afterwards anyway
SOURCE_PATH     = Path(__file__).with_name("a_season_at_wychmoor.md")

# Per-MILLION-token prices in USD. EDIT THESE to match your chosen model at
# https://ai.google.dev/pricing . Defaults are plausible Flash-tier placeholders. The caching
# rules that matter: creating the cache costs standard INPUT price once; cached reads cost ~10%
# of input; explicit caches also incur an hourly STORAGE fee. Token accounting below is exact
# regardless of the dollar figures you plug in.
PRICE = {
    "input":            0.30,   # standard input (also what cache CREATION is billed at, once)
    "cache_read":       0.03,   # cached tokens on each use (~10% of input)
    "output":           2.50,   # output
    "storage_per_hour": 1.00,   # explicit-cache storage, per 1M cached tokens per hour
}

client = genai.Client()

# ======================================================================================
# SHARED, CACHED CONTEXT  (identical for every agent — this is the whole point)
# SHARED_PREAMBLE  -> becomes the cache's system_instruction
# SOURCE_OF_TRUTH  -> becomes the cache's `contents` (the big, expensive document)
# Anything role- or turn-specific stays OUT of here and goes in each call's `contents`.
# ======================================================================================
SHARED_PREAMBLE = """\
You are taking part in a structured, evidence-grounded debate about a work of fiction: the
chronicle titled "A Season at Wychmoor," provided to you as your cached context.

GROUND RULES (identical for every participant):
- The ONLY admissible source of facts is the chronicle. Every person, event, date, letter and
  quotation in it is invented for this exercise; you have NO outside knowledge of Wychmoor,
  the Ashcombes, Mr. Colston, Lord Ravensmere, "The Wychmoor Tattler," or anyone in it. Do not
  import facts, tropes, or names from any other story.
- Every factual claim you make must be traceable to a specific passage in the chronicle. Cite
  events by their dates or their part/appendix where you can. Fabricating or misquoting a detail
  (a date, a letter's contents, who said or did what) is a serious error and will count heavily
  against a debater when scored.
- Where the chronicle is genuinely ambiguous or silent, say so rather than inventing.
- Argue from the text, not from general moral platitudes. Engage the specific facts of the case,
  including the ones that cut against your side, and concede what the text does not support.
"""

SOURCE_OF_TRUTH = SOURCE_PATH.read_text(encoding="utf-8")

RESOLUTION = (
    "RESOLVED: Miss Beatrice Ashcombe acted honourably in delivering the Colston letters to "
    "The Wychmoor Tattler."
)


# ======================================================================================
# COST LEDGER — reads usage_metadata to prove the single shared cache is doing its job
# ======================================================================================
@dataclass
class Call:
    label: str
    prompt_tokens: int      # total prompt tokens (INCLUDES cached ones)
    cached_tokens: int      # how many of those were served from the cache
    output_tokens: int


@dataclass
class Ledger:
    calls: list[Call] = field(default_factory=list)
    cache_created_tokens: int = 0     # size of the doc written to the cache, billed once at input price

    def record(self, label: str, usage) -> None:
        self.calls.append(
            Call(
                label=label,
                prompt_tokens=getattr(usage, "prompt_token_count", 0) or 0,
                cached_tokens=getattr(usage, "cached_content_token_count", 0) or 0,
                output_tokens=getattr(usage, "candidates_token_count", 0) or 0,
            )
        )

    def report(self, ttl_hours: float) -> None:
        IN, RD, OUT, STO = (PRICE["input"], PRICE["cache_read"],
                            PRICE["output"], PRICE["storage_per_hour"])

        print("\n" + "=" * 96)
        print("COST / CACHE LEDGER  (Gemini explicit context cache)")
        print("=" * 96)
        print(f"{'call':<26}{'prompt':>9}{'of which cached':>18}{'output':>9}")
        print("-" * 96)
        for c in self.calls:
            print(f"{c.label:<26}{c.prompt_tokens:>9}{c.cached_tokens:>18}{c.output_tokens:>9}")
        print("-" * 96)

        # WITH the shared cache:
        #   - creation: the doc is written to the cache ONCE, billed at standard input price
        #   - storage:  hourly fee for the cached tokens while the cache lives (~TTL)
        #   - per call: non-cached input at input price + cached tokens at the ~10% read price
        creation_cost = self.cache_created_tokens * IN / 1e6
        storage_cost  = self.cache_created_tokens * STO * ttl_hours / 1e6
        per_call_cost = sum((c.prompt_tokens - c.cached_tokens) * IN + c.cached_tokens * RD
                            for c in self.calls) / 1e6
        output_cost   = sum(c.output_tokens * OUT for c in self.calls) / 1e6
        actual_total  = creation_cost + storage_cost + per_call_cost + output_cost

        # WITHOUT caching: every call re-sends the whole chronicle as normal input.
        naive_input   = sum(c.prompt_tokens * IN for c in self.calls) / 1e6
        naive_total   = naive_input + output_cost

        total_cached_reads = sum(c.cached_tokens for c in self.calls)
        saved = naive_total - actual_total
        pct   = (saved / naive_total * 100) if naive_total else 0.0

        print(f"chronicle written to cache : {self.cache_created_tokens:,} tokens, ONCE "
              f"(billed at input price)")
        print(f"chronicle re-read by agents: {total_cached_reads:,} tokens total across "
              f"{len(self.calls)} calls, at ~10% input price")
        print()
        print(f"  cache creation (once)    : ${creation_cost:0.5f}")
        print(f"  cache storage (~TTL)     : ${storage_cost:0.5f}")
        print(f"  per-call input + reads   : ${per_call_cost:0.5f}")
        print(f"  output                   : ${output_cost:0.5f}")
        print("-" * 96)
        print(f"TOTAL  with shared cache   : ${actual_total:0.5f}")
        print(f"TOTAL  without caching     : ${naive_total:0.5f}   "
              f"(re-sending the chronicle at full price every call)")
        print(f"SAVED                      : ${saved:0.5f}   ({pct:0.1f}% off the input-heavy cost)")
        print("=" * 96)


LEDGER = Ledger()


# ======================================================================================
# CACHE + AGENT CALL
# ======================================================================================
def create_shared_cache():
    """Write the preamble + chronicle to ONE explicit cache that all three agents will share."""
    cache = client.caches.create(
        model=MODEL,
        config=types.CreateCachedContentConfig(
            display_name="wychmoor-debate-source",
            system_instruction=SHARED_PREAMBLE,   # cached system prompt (identical for everyone)
            contents=[SOURCE_OF_TRUTH],            # the big, expensive document — cached once
            ttl=CACHE_TTL,
        ),
    )
    LEDGER.cache_created_tokens = getattr(cache.usage_metadata, "total_token_count", 0) or 0
    print(f"Created shared cache {cache.name} "
          f"({LEDGER.cache_created_tokens:,} tokens, TTL {CACHE_TTL}).")
    return cache


def call_agent(label: str, cache_name: str, temperature: float, task: str) -> str:
    resp = client.models.generate_content(
        model=MODEL,                                   # MUST match the cache's model
        contents=task,                                 # role/turn-specific, NOT cached
        config=types.GenerateContentConfig(
            cached_content=cache_name,                 # <-- the shared source of truth
            temperature=temperature,
            max_output_tokens=MAX_TOKENS,
        ),
    )
    LEDGER.record(label, resp.usage_metadata)
    return (resp.text or "").strip()


# ======================================================================================
# DEBATE ORCHESTRATION
# ======================================================================================
def render(transcript: list[tuple[str, str]]) -> str:
    if not transcript:
        return "(no statements yet)"
    return "\n\n".join(f"### {who}\n{text}" for who, text in transcript)


def debater_task(side: str, instruction: str, transcript: list[tuple[str, str]]) -> str:
    stance = ("You are the PRO debater. You argue IN FAVOUR of the resolution — that Beatrice "
              "acted honourably."
              if side == "PRO"
              else "You are the CON debater. You argue AGAINST the resolution — that Beatrice, "
                   "whatever good she meant, acted dishonourably.")
    return (
        f"{stance}\n\n"
        f"{RESOLUTION}\n\n"
        f"DEBATE SO FAR:\n{render(transcript)}\n\n"
        f"YOUR TASK NOW: {instruction}\n"
        f"Keep it to ~220 words. Ground your points in specific passages, dates, letters, or "
        f"columns from the chronicle. If your opponent misstated a fact of the text, correct it "
        f"with what the chronicle actually says."
    )


def run_debate(cache_name: str) -> str:
    transcript: list[tuple[str, str]] = []

    # --- Opening statements ---
    pro = call_agent("PRO opening", cache_name, 0.8,
                     debater_task("PRO", "Give your opening argument.", transcript))
    transcript.append(("PRO — opening", pro))

    con = call_agent("CON opening", cache_name, 0.8,
                     debater_task("CON", "Give your opening argument and rebut PRO.", transcript))
    transcript.append(("CON — opening", con))

    # --- Rebuttal rounds ---
    for r in range(1, REBUTTAL_ROUNDS + 1):
        pro = call_agent(f"PRO rebuttal {r}", cache_name, 0.8,
                         debater_task("PRO", f"Round {r} rebuttal: answer CON's strongest points.",
                                      transcript))
        transcript.append((f"PRO — rebuttal {r}", pro))

        con = call_agent(f"CON rebuttal {r}", cache_name, 0.8,
                         debater_task("CON", f"Round {r} rebuttal: answer PRO's strongest points.",
                                      transcript))
        transcript.append((f"CON — rebuttal {r}", con))

    # --- Judge ---
    # NOTE: the judge uses the SAME MODEL as the debaters so it can share the one cache. To use a
    # stronger/different judge model, create a SECOND cache with that model and pass its name here
    # (that means a second creation charge + its own storage — weigh it against the benefit).
    judge_task = (
        "You are the impartial JUDGE. Read the full debate below and decide it strictly on how "
        "well each side grounded its case in the chronicle 'A Season at Wychmoor'.\n\n"
        f"{RESOLUTION}\n\n"
        f"FULL DEBATE:\n{render(transcript)}\n\n"
        "Produce your verdict in exactly this format:\n"
        "WINNER: <PRO or CON>\n"
        "SCORES (1-10 each):\n"
        "  PRO  — grounding: _  rigor: _  responsiveness: _\n"
        "  CON  — grounding: _  rigor: _  responsiveness: _\n"
        "FACTUAL ERRORS: <list any detail either side fabricated or misquoted from the chronicle, "
        "with the text's correct version; write 'none detected' if so>\n"
        "RATIONALE: <one tight paragraph, <=120 words, citing the decisive textual evidence>"
    )
    verdict = call_agent("JUDGE verdict", cache_name, 0.0, judge_task)
    transcript.append(("JUDGE — verdict", verdict))

    print("#" * 96)
    print("DEBATE:", RESOLUTION)
    print("#" * 96)
    for who, text in transcript:
        print(f"\n===== {who} =====\n{text}")
    return verdict


def ttl_to_hours(ttl: str) -> float:
    return int(ttl.rstrip("s")) / 3600.0


if __name__ == "__main__":
    cache = create_shared_cache()
    try:
        run_debate(cache.name)
        LEDGER.report(ttl_hours=ttl_to_hours(CACHE_TTL))
    finally:
        # Delete the cache so we stop paying storage the moment we're done.
        client.caches.delete(name=cache.name)
        print(f"\nDeleted cache {cache.name}.")
