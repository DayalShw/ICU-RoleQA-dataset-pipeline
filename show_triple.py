"""
show_triple.py — print one or more question triples in readable form.

The records in dataset_master.jsonl each embed the ENTIRE source guideline in
a "context" field, which makes the raw file impossible to read. This prints
only what you need to judge a triple: the question, the three answers, and the
similarity scores.

USAGE
    python show_triple.py                      # 5 most similar triples
    python show_triple.py Q-BB8C5D1A_045       # one specific triple
    python show_triple.py Q-BB8C5D1A_045 Q-BB8C5D1A_053
    python show_triple.py --top 10             # 10 most similar
    python show_triple.py --all                # every triple, most similar first
    python show_triple.py --full Q-BB8C5D1A_045   # answers not truncated
    python show_triple.py --file data/dataset_master_082.jsonl --top 3

WHAT TO LOOK FOR
    Read the three answers and ask one question:
    would a physician, a nurse and a medical student each find THEIR answer
    more useful than the other two?

    If yes, the triple is properly differentiated regardless of its similarity
    score. If all three say the same thing in different words, it is not.

    That judgement, applied across a range of similarity scores, is what sets
    the SIMILARITY_MAX threshold in config.py.
"""

import os
import sys
import json
import textwrap

import config as C

WIDTH = 84
PREVIEW_CHARS = 700          # per answer, unless --full


def load(path):
    records = []
    if not os.path.exists(path):
        raise SystemExit(f"No file at {path}")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def max_sim(rec):
    sims = rec.get("metadata", {}).get("similarities", {})
    return max(sims.values()) if sims else 0.0


def show(rec, full=False):
    meta = rec.get("metadata", {})
    sims = meta.get("similarities", {})
    words = meta.get("word_counts", {})

    print("=" * WIDTH)
    print(f"{rec.get('id')}    [{meta.get('question_type', '?')}]"
          f"    {rec.get('source_partition', '?')} / {rec.get('source_license', '?')}")
    print("-" * WIDTH)

    if sims:
        # The pair with the HIGHEST score is what the threshold acts on,
        # because stage4_differentiation takes the maximum of the three.
        top = max(sims, key=sims.get)
        for k, v in sorted(sims.items(), key=lambda kv: -kv[1]):
            marker = "  <-- highest, this is what the threshold sees" if k == top else ""
            print(f"  {k:20} {v:.3f}{marker}")
    print()

    print("QUESTION")
    for line in textwrap.wrap(rec.get("question", ""), WIDTH - 2):
        print(f"  {line}")
    print()

    for role in ("physician", "nurse", "student"):
        answer = rec.get("answers", {}).get(role, "")
        wc = words.get(role)
        limit = C.WORD_LIMITS.get(role)
        tag = f"  ({wc} words, guideline {limit})" if wc else ""
        print(f"--- {role.upper()}{tag} ---")
        text = answer if full else answer[:PREVIEW_CHARS]
        for para in text.split("\n"):
            if not para.strip():
                print()
                continue
            for line in textwrap.wrap(para, WIDTH - 2):
                print(f"  {line}")
        if not full and len(answer) > PREVIEW_CHARS:
            print(f"  [...{len(answer) - PREVIEW_CHARS} more characters "
                  f"— use --full to see all]")
        print()


def main():
    args = sys.argv[1:]
    full = "--full" in args
    show_all = "--all" in args
    args = [a for a in args if a not in ("--full", "--all")]

    path = C.MASTER_PATH
    if "--file" in args:
        i = args.index("--file")
        path = args[i + 1]
        args = args[:i] + args[i + 2:]

    top_n = 5
    if "--top" in args:
        i = args.index("--top")
        top_n = int(args[i + 1])
        args = args[:i] + args[i + 2:]

    ids = [a for a in args if not a.startswith("--")]

    records = load(path)
    print(f"{len(records)} triples in {os.path.basename(path)}\n")

    if ids:
        found = {r["id"] for r in records}
        for qid in ids:
            if qid not in found:
                print(f"  !! {qid} is NOT in this file.")
                print(f"     Triples DROPPED by a filter are never written to")
                print(f"     disk - only their scores appear in the drop log.")
                print(f"     To read a dropped triple, raise SIMILARITY_MAX in")
                print(f"     config.py and re-run the pipeline.\n")
        selected = [r for r in records if r["id"] in ids]
    elif show_all:
        selected = sorted(records, key=max_sim, reverse=True)
    else:
        selected = sorted(records, key=max_sim, reverse=True)[:top_n]
        print(f"(showing the {len(selected)} MOST SIMILAR triples — "
              f"the hardest cases to judge)\n")

    for rec in selected:
        show(rec, full=full)

    if selected and not ids:
        print("=" * WIDTH)
        print("For each triple above: would a physician, a nurse and a student")
        print("each find THEIR answer more useful than the other two?")
        print("Where that stops being true is where SIMILARITY_MAX belongs.")


if __name__ == "__main__":
    main()
