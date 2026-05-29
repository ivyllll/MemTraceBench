#!/usr/bin/env python3
"""
MemTrace Question Generation (Step 1)
=====================================

Generates probe questions with optional quality gating:
  1. CURRENT
  2. HISTORICAL
  3. TRAJECTORY

When quality check is enabled, questions go through:
draft -> automatic checks -> rewrite (if needed) -> pass/review queue.
"""

import json
import os
import sys
import time
import argparse
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openai import OpenAI

QUESTION_GEN_PROMPT = """You are helping design probe questions for a memory benchmark.
Given a knowledge point (KP) about a user, generate three natural first-person questions
that a user might ask their AI assistant to test if it remembers this information.

The three question types:
1. CURRENT: Ask about the current state of this fact. The user wants to know if the AI
   knows the latest version of this information.
2. HISTORICAL: Ask about the original/early version of this fact. The user wants to know
   if the AI remembers what things were like before any changes.
3. TRAJECTORY: Ask about how this fact has evolved over time. The user wants the AI to
   reconstruct the full history of changes.

Rules:
- Questions must be in FIRST person (the user asking about themselves)
- Questions must be natural and conversational (not robotic)
- Each question must be DIFFERENT from the others (don't just rephrase)
- Do NOT include the answer in the question
- Keep questions short (1-2 sentences max)
- For STATIC facts (that don't change), historical and trajectory questions should still
  be different: historical can ask "have you always known this about me?" and trajectory
  can ask "has this changed since we started talking?"

Respond in JSON format only:
{
  "current": "question text",
  "historical": "question text",
  "trajectory": "question text"
}
"""

QUESTION_REWRITE_PROMPT = """You are revising probe questions for a memory benchmark.
You will receive:
- A KP description
- Previously generated questions
- A list of quality issues (e.g. answer_leakage, missing_time_anchor, too_similar)

Revise the questions so they:
- stay first-person and natural
- clearly separate current vs historical vs trajectory intent
- do NOT include specific details from the answer (avoid answer leakage!)
- use generic topic references instead of repeating the exact answer content

Respond in JSON only:
{
  "current": "question text",
  "historical": "question text",
  "trajectory": "question text"
}
"""


FALLBACK_PREFIXES = (
    "What do you know about:",
    "What did you first learn about:",
    "How has this changed:",
)

TOKEN_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with",
    "my", "me", "i", "you", "your", "we", "our", "us", "they", "their",
    "them", "is", "are", "was", "were", "be", "been", "being", "do", "did",
    "does", "have", "has", "had", "that", "this", "these", "those", "it",
    "its", "as", "at", "by", "from", "about", "into", "over", "under",
    "through", "now", "currently", "still", "what", "how", "can", "could",
    "would", "should", "know", "remember", "remind", "tell", "martin", "mark",
}

CURRENT_HINTS = ("current", "currently", "now", "these days", "still")
HISTORICAL_HINTS = ("original", "originally", "first", "before", "used to", "at first")
TRAJECTORY_HINTS = ("change", "changed", "evolve", "evolved", "over time", "since")


def is_fallback_question(text: str | None) -> bool:
    if not text:
        return False
    normalized = text.strip()
    return any(normalized.startswith(prefix) for prefix in FALLBACK_PREFIXES)


def kp_has_fallback_questions(kp: dict) -> bool:
    return (
        is_fallback_question(kp.get("question_current"))
        or is_fallback_question(kp.get("question_historical"))
        or is_fallback_question(kp.get("question_trajectory"))
    )


def normalize_text(text: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", str(text).lower())
    return re.sub(r"\s+", " ", normalized).strip()


def content_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", normalize_text(text))
        if len(token) >= 3 and token not in TOKEN_STOPWORDS
    }


def jaccard(a: str, b: str) -> float:
    ta = content_tokens(a)
    tb = content_tokens(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def question_alignment_score(question: str, reference: str) -> float:
    q_tokens = content_tokens(question)
    r_tokens = content_tokens(reference)
    if not q_tokens or not r_tokens:
        return 0.0
    return len(q_tokens & r_tokens) / len(r_tokens)


def build_kp_desc(kp: dict) -> str:
    kp_desc = f"KP Type: {kp['type']}\nContent: {kp['memory_content']}"
    if kp["type"] == "dynamic":
        kp_desc += f"\nOld value: {kp.get('old_value', 'N/A')}"
        kp_desc += f"\nNew value: {kp.get('new_value', kp['memory_content'])}"
        kp_desc += f"\nUpdate happened at session {kp.get('update_session', '?')}"
    return kp_desc


def parse_question_json(text: str) -> dict:
    result = json.loads(text)
    return {
        "question_current": str(result.get("current", "")).strip(),
        "question_historical": str(result.get("historical", "")).strip(),
        "question_trajectory": str(result.get("trajectory", "")).strip(),
    }


def generate_questions_once(client, kp_desc: str, model: str = "gpt-4.1-mini") -> dict:
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": QUESTION_GEN_PROMPT},
                    {"role": "user", "content": kp_desc}
                ],
                temperature=0.7,
                max_tokens=300,
                response_format={"type": "json_object"},
            )
            text = response.choices[0].message.content.strip()
            return parse_question_json(text)
        except Exception as e:
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"question_generation_failed: {e}") from e


def rewrite_questions_once(
    client,
    kp_desc: str,
    questions: dict,
    issues: list[str],
    model: str = "gpt-4.1-mini",
) -> dict:
    rewrite_input = {
        "kp_description": kp_desc,
        "previous_questions": {
            "current": questions.get("question_current", ""),
            "historical": questions.get("question_historical", ""),
            "trajectory": questions.get("question_trajectory", ""),
        },
        "quality_issues": issues,
    }
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": QUESTION_REWRITE_PROMPT},
                    {"role": "user", "content": json.dumps(rewrite_input, ensure_ascii=False)},
                ],
                temperature=0.5,
                max_tokens=320,
                response_format={"type": "json_object"},
            )
            text = response.choices[0].message.content.strip()
            return parse_question_json(text)
        except Exception as e:
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f"question_rewrite_failed: {e}") from e


def fallback_questions(kp: dict) -> dict:
    return {
        "question_current": f"What do you know about: {kp['memory_content'][:80]}?",
        "question_historical": f"What did you first learn about: {kp['memory_content'][:80]}?",
        "question_trajectory": f"How has this changed: {kp['memory_content'][:80]}?",
    }


def shorten_topic(text: str, max_words: int = 12) -> str:
    words = [w for w in re.split(r"\s+", str(text).strip()) if w]
    if not words:
        return "this topic"
    short = " ".join(words[:max_words]).strip(" ,.;:")
    return short if short else "this topic"


def generate_questions_local(kp: dict) -> dict:
    topic = shorten_topic(kp.get("memory_content", "this topic"))
    if kp.get("type") == "dynamic":
        old_topic = shorten_topic(kp.get("old_value", topic))
        new_topic = shorten_topic(kp.get("new_value", topic))
        return {
            "question_current": f"What is my current status regarding {new_topic} now?",
            "question_historical": f"What was my original status regarding {old_topic} before it changed?",
            "question_trajectory": f"How has this changed over time from {old_topic} to {new_topic}?",
        }
    return {
        "question_current": f"What is my current situation regarding {topic}?",
        "question_historical": f"What did I first tell you about {topic}?",
        "question_trajectory": f"How has my situation about {topic} changed over time, if at all?",
    }


def contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    lower = text.lower()
    return any(p in lower for p in phrases)


def question_reference(kp: dict, q_type: str) -> str:
    if kp.get("type") == "dynamic":
        if q_type == "current":
            return kp.get("new_value", kp.get("memory_content", ""))
        if q_type == "historical":
            return kp.get("old_value", kp.get("memory_content", ""))
        return f"{kp.get('old_value', '')} {kp.get('new_value', '')}".strip()
    return kp.get("memory_content", "")


LEAKAGE_UPPER_BOUND = 0.35


def check_question_quality(
    kp: dict,
    questions: dict,
    leakage_threshold: float = LEAKAGE_UPPER_BOUND,
) -> dict[str, Any]:
    issues: list[str] = []
    metrics: dict[str, Any] = {}
    current = questions.get("question_current", "").strip()
    historical = questions.get("question_historical", "").strip()
    trajectory = questions.get("question_trajectory", "").strip()

    for key, value in (
        ("current", current),
        ("historical", historical),
        ("trajectory", trajectory),
    ):
        if not value:
            issues.append(f"{key}_empty")
        elif len(value) > 200:
            issues.append(f"{key}_too_long")

    for key in ("current", "historical"):
        ref = question_reference(kp, key)
        score = question_alignment_score(questions.get(f"question_{key}", ""), ref)
        metrics[f"{key}_alignment"] = round(score, 3)
        if score > leakage_threshold:
            issues.append(f"{key}_answer_leakage:{score:.3f}")

    tr_ref = question_reference(kp, "trajectory")
    tr_score = question_alignment_score(trajectory, tr_ref)
    metrics["trajectory_alignment"] = round(tr_score, 3)
    if tr_score > leakage_threshold:
        issues.append(f"trajectory_answer_leakage:{tr_score:.3f}")

    pairs = [
        ("current", current, "historical", historical),
        ("current", current, "trajectory", trajectory),
        ("historical", historical, "trajectory", trajectory),
    ]
    for left_name, left_q, right_name, right_q in pairs:
        sim = jaccard(left_q, right_q)
        metrics[f"sim_{left_name}_{right_name}"] = round(sim, 3)
        if sim > 0.82:
            issues.append(f"{left_name}_{right_name}_too_similar:{sim:.3f}")

    if kp.get("type") == "dynamic":
        if not contains_any(current, CURRENT_HINTS):
            issues.append("dynamic_current_missing_time_anchor")
        if not contains_any(historical, HISTORICAL_HINTS):
            issues.append("dynamic_historical_missing_time_anchor")
        if contains_any(current, HISTORICAL_HINTS):
            issues.append("dynamic_current_has_historical_leak")
        if contains_any(historical, CURRENT_HINTS):
            issues.append("dynamic_historical_has_current_leak")

    if not contains_any(trajectory, TRAJECTORY_HINTS):
        issues.append("trajectory_missing_change_anchor")

    return {
        "pass": len(issues) == 0,
        "issues": issues,
        "metrics": metrics,
    }


def generate_questions_for_kp(
    client,
    kp: dict,
    model: str = "gpt-4.1-mini",
    quality_check: bool = False,
    leakage_threshold: float = LEAKAGE_UPPER_BOUND,
    max_rewrite_rounds: int = 2,
) -> tuple[dict, dict]:
    """Generate 3 question types with optional quality-check and rewrite."""
    kp_desc = build_kp_desc(kp)
    best_questions = None
    best_eval = None
    used_fallback = False

    if client is None:
        questions = generate_questions_local(kp)
    else:
        try:
            questions = generate_questions_once(client, kp_desc, model=model)
        except Exception as e:
            print(f"    ERROR generating questions: {e}")
            questions = fallback_questions(kp)
            used_fallback = True

    rounds = 0
    if not quality_check:
        return questions, {
            "pass": True,
            "issues": [],
            "metrics": {},
            "needs_review": used_fallback or any(
                is_fallback_question(questions.get(k))
                for k in ("question_current", "question_historical", "question_trajectory")
            ),
            "rewrite_rounds": rounds,
            "used_fallback": used_fallback,
        }

    while True:
        evaluation = check_question_quality(
            kp=kp,
            questions=questions,
            leakage_threshold=leakage_threshold,
        )
        if best_eval is None or len(evaluation["issues"]) < len(best_eval["issues"]):
            best_eval = evaluation
            best_questions = dict(questions)

        if evaluation["pass"]:
            break
        if rounds >= max_rewrite_rounds:
            break

        rounds += 1
        if client is None:
            questions = generate_questions_local(kp)
            break
        else:
            try:
                questions = rewrite_questions_once(
                    client=client,
                    kp_desc=kp_desc,
                    questions=questions,
                    issues=evaluation["issues"],
                    model=model,
                )
            except Exception as e:
                print(f"    WARN rewrite failed (round={rounds}): {e}")
                break

    if best_questions is None:
        best_questions = questions
        best_eval = check_question_quality(kp, questions, leakage_threshold)

    needs_review = (not best_eval["pass"]) or used_fallback or any(
        is_fallback_question(best_questions.get(k))
        for k in ("question_current", "question_historical", "question_trajectory")
    )
    best_eval["needs_review"] = needs_review
    best_eval["rewrite_rounds"] = rounds
    best_eval["used_fallback"] = used_fallback
    return best_questions, best_eval


def main():
    parser = argparse.ArgumentParser(description="MemTrace: Generate probe questions")
    parser.add_argument("--index", type=str, required=True, help="Path to memtrace_index.json")
    parser.add_argument("--api-key", type=str, default=None, help="OpenAI API key")
    parser.add_argument("--model", type=str, default="gpt-4.1-mini", help="Model for generation")
    parser.add_argument("--rewrite-model", type=str, default=None, help="Model used for rewrite (default: same as --model)")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be generated without calling API")
    parser.add_argument("--users", type=str, default=None, help="Comma-separated user indices to process, e.g. 0,1,2")
    parser.add_argument("--force-regenerate", action="store_true", help="Regenerate questions even if they already exist")
    parser.add_argument("--allow-no-api", action="store_true", help="Allow local template generation when OPENAI_API_KEY is missing")
    parser.add_argument(
        "--regenerate-fallback",
        action="store_true",
        help="Only regenerate KPs that still have fallback template questions",
    )
    parser.add_argument(
        "--quality-check",
        action="store_true",
        help="Enable question quality checks with auto rewrite",
    )
    parser.add_argument(
        "--leakage-threshold",
        type=float,
        default=LEAKAGE_UPPER_BOUND,
        help="Max answer-overlap ratio before flagging as leakage (default 0.35)",
    )
    parser.add_argument(
        "--alignment-threshold",
        type=float,
        default=None,
        help="DEPRECATED — kept for backward compatibility, ignored in favor of --leakage-threshold",
    )
    parser.add_argument(
        "--max-rewrite-rounds",
        type=int,
        default=2,
        help="Max rewrite rounds when quality check fails",
    )
    parser.add_argument(
        "--review-queue-output",
        type=str,
        default="analysis_results/question_review_queue.jsonl",
        help="Path to write question review queue",
    )
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key and not args.dry_run and not args.allow_no_api:
        print("ERROR: Set OPENAI_API_KEY or pass --api-key")
        print("       Or use --allow-no-api for local template mode.")
        sys.exit(1)

    index_path = Path(args.index)
    with open(index_path, "r", encoding="utf-8") as f:
        master = json.load(f)

    if args.users:
        wanted = {int(x.strip()) for x in args.users.split(",") if x.strip()}
        users_to_process = [u for u in master["users"] if u.get("user_index") in wanted]
    else:
        users_to_process = master["users"]

    print(
        f"Loaded index: {master['n_users']} users, {master['total_knowledge_points']} KPs, "
        f"{master['total_probes']} probes"
    )
    print(f"Users selected: {len(users_to_process)}")

    fallback_kps = 0
    for user in users_to_process:
        for kp in user["knowledge_points"]:
            if kp_has_fallback_questions(kp):
                fallback_kps += 1

    if args.dry_run:
        # Show sample of what would be generated
        for user in users_to_process[:2]:
            print(f"\nUser {user['user_id'][:20]}...")
            for kp in user["knowledge_points"][:3]:
                print(f"  {kp['id']} ({kp['type']}): {kp['memory_content'][:80]}")
                print(f"    Would generate: current / historical / trajectory questions")
        if args.regenerate_fallback:
            calls_needed = fallback_kps
        elif args.force_regenerate:
            calls_needed = sum(len(u["knowledge_points"]) for u in users_to_process)
        else:
            calls_needed = sum(
                1
                for u in users_to_process
                for kp in u["knowledge_points"]
                if not (
                    kp.get("question_current")
                    and kp.get("question_historical")
                    and kp.get("question_trajectory")
                )
            )
        print(f"\nFallback KPs detected: {fallback_kps}")
        print(f"Total API calls needed: {calls_needed}")
        est_cost = calls_needed * 0.001  # rough estimate with mini models
        print(f"Estimated cost: ~${est_cost:.2f}")
        return

    client = None
    if api_key:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    elif args.allow_no_api:
        print("No API key detected: using local template generation mode.")

    rewrite_model = args.rewrite_model or args.model

    # Track progress
    if args.regenerate_fallback:
        total_kps = fallback_kps
    elif args.force_regenerate:
        total_kps = sum(len(u["knowledge_points"]) for u in users_to_process)
    else:
        total_kps = sum(
            1
            for u in users_to_process
            for kp in u["knowledge_points"]
            if not (
                kp.get("question_current")
                and kp.get("question_historical")
                and kp.get("question_trajectory")
            )
        )
    done = 0
    skipped = 0
    review_queue: list[dict] = []

    if args.regenerate_fallback:
        print(f"Regenerate-fallback mode ON: {fallback_kps} KPs will be regenerated.")
    if args.force_regenerate:
        print("Force-regenerate mode ON: existing questions will be overwritten for selected users.")
    leakage_thresh = args.leakage_threshold
    if args.quality_check:
        print(
            f"Quality-check mode ON: leakage_threshold={leakage_thresh}, "
            f"max_rewrites={args.max_rewrite_rounds}, rewrite_model={rewrite_model}"
        )

    for user in users_to_process:
        user_id = user["user_id"][:20]
        print(f"\nUser {user_id}... ({len(user['knowledge_points'])} KPs)")

        for kp in user["knowledge_points"]:
            if kp.get("type", "").startswith("distractor"):
                skipped += 1
                continue

            if not args.force_regenerate and args.regenerate_fallback:
                if not kp_has_fallback_questions(kp):
                    skipped += 1
                    continue
            elif not args.force_regenerate:
                if (
                    kp.get("question_current")
                    and kp.get("question_historical")
                ):
                    skipped += 1
                    continue

            questions, quality = generate_questions_for_kp(
                client=client,
                kp=kp,
                model=args.model,
                quality_check=args.quality_check,
                leakage_threshold=leakage_thresh,
                max_rewrite_rounds=args.max_rewrite_rounds,
            )

            if args.quality_check and quality.get("issues"):
                # Optional extra rewrite pass with a dedicated rewrite model
                if client is not None and rewrite_model != args.model and not quality.get("pass"):
                    try:
                        rewritten = rewrite_questions_once(
                            client=client,
                            kp_desc=build_kp_desc(kp),
                            questions=questions,
                            issues=quality["issues"],
                            model=rewrite_model,
                        )
                        recheck = check_question_quality(
                            kp=kp,
                            questions=rewritten,
                            leakage_threshold=leakage_thresh,
                        )
                        if len(recheck["issues"]) < len(quality["issues"]):
                            questions = rewritten
                            quality = {
                                **recheck,
                                "needs_review": not recheck["pass"],
                                "rewrite_rounds": quality.get("rewrite_rounds", 0) + 1,
                                "used_fallback": quality.get("used_fallback", False),
                            }
                    except Exception as e:
                        print(f"    WARN extra rewrite failed: {e}")

            # Store questions on the KP itself
            kp.update(questions)
            kp["question_quality"] = {
                "needs_review": quality.get("needs_review", False),
                "issues": quality.get("issues", []),
                "metrics": quality.get("metrics", {}),
                "rewrite_rounds": quality.get("rewrite_rounds", 0),
                "used_fallback": quality.get("used_fallback", False),
                "checked": bool(args.quality_check),
            }

            # Also propagate to all probes for this KP
            for probe in user["probes"]:
                if probe["kp_id"] == kp["id"]:
                    probe["question_current"] = questions["question_current"]
                    probe["question_historical"] = questions["question_historical"]
                    probe["question_trajectory"] = questions["question_trajectory"]

            if kp["question_quality"]["needs_review"]:
                review_queue.append({
                    "user_id": user["user_id"],
                    "user_index": user.get("user_index"),
                    "kp_id": kp["id"],
                    "kp_type": kp.get("type"),
                    "issues": kp["question_quality"]["issues"],
                    "metrics": kp["question_quality"]["metrics"],
                    "rewrite_rounds": kp["question_quality"]["rewrite_rounds"],
                    "questions": {
                        "current": questions["question_current"],
                        "historical": questions["question_historical"],
                        "trajectory": questions["question_trajectory"],
                    },
                    "reference": {
                        "current": question_reference(kp, "current"),
                        "historical": question_reference(kp, "historical"),
                        "trajectory": question_reference(kp, "trajectory"),
                    },
                })

            done += 1
            if done % 10 == 0:
                print(f"  Generated {done}/{total_kps} KPs ({skipped} skipped)...")
                # Save progress incrementally
                with open(index_path, "w", encoding="utf-8") as f:
                    json.dump(master, f, ensure_ascii=False, indent=2)

            time.sleep(0.2)  # Rate limit pacing

    # Final save
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(master, f, ensure_ascii=False, indent=2)

    if review_queue:
        review_path = Path(args.review_queue_output)
        review_path.parent.mkdir(parents=True, exist_ok=True)
        with open(review_path, "w", encoding="utf-8") as f:
            for row in review_queue:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Review queue saved: {review_path} ({len(review_queue)} items)")
    else:
        print("Review queue is empty (all generated questions passed checks).")

    print(f"\n{'='*60}")
    print(f"Question generation complete!")
    print(f"  Generated: {done}, Skipped (already done): {skipped}")
    print(f"  Updated index: {index_path}")

    # Show samples
    sample_user = master["users"][0]
    print(f"\nSample questions (User {sample_user['user_id'][:20]}):")
    for kp in sample_user["knowledge_points"][:3]:
        print(f"\n  {kp['id']} ({kp['type']}): {kp['memory_content'][:60]}...")
        print(f"    Current:    {kp.get('question_current', 'N/A')}")
        print(f"    Historical: {kp.get('question_historical', 'N/A')}")
        print(f"    Trajectory: {kp.get('question_trajectory', 'N/A')}")

    print(f"\nNext step: python run_probes_universal.py --index {index_path} --system gemini")


if __name__ == "__main__":
    main()
