#!/usr/bin/env python3
"""
MemTrace Full-Scale Data Preparation (Step 0)
=============================================
Processes ALL 20 users from HaluMem-Medium:
  1. Selects 40-50 knowledge points per user (static, dynamic, preference, distractor-adjacent)
  2. Designs 5-7 time windows with logarithmic spacing + density around update events
  3. Computes ground truth per KP per window
  4. Outputs a single JSON file ready for question generation + probing

Usage:
    python prepare_all_users.py [--dataset-path PATH] [--output-dir DIR] [--max-users N]
"""

import json
import re
import math
import argparse
from pathlib import Path
from collections import defaultdict

# ─────────────────────── Configuration ───────────────────────

TARGET_KPS_PER_USER = 45
TARGET_STATIC = 15
TARGET_DYNAMIC = 15
TARGET_PREFERENCE = 10
TARGET_DISTRACTOR_ADJ = 5
TARGET_WINDOWS = 10  # will be 5-7 depending on session count

PREFERENCE_KEYWORDS = re.compile(
    r"\b(prefer|like[sd]?|love[sd]?|enjoy[sd]?|favou?rite|fond of|passion|hobby|hobbies|interest)\b",
    re.IGNORECASE,
)

DISTRACTOR_KEYWORDS = re.compile(
    r"\b(actually|correction|no[,;]|wrong|mistake|not true)\b", re.IGNORECASE
)

TOKEN_STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with",
    "my", "me", "i", "you", "your", "we", "our", "us", "they", "their",
    "them", "is", "are", "was", "were", "be", "been", "being", "do", "did",
    "does", "have", "has", "had", "that", "this", "these", "those", "it",
    "its", "as", "at", "by", "from", "about", "into", "over", "under",
    "through", "now", "currently", "still", "always", "martin", "mark",
}

# ─────────────────────── Intra-Session Consistency Check ───────────────────────
# Antonym pairs: if a candidate MP uses one side but the majority of same-session
# MPs about the same topic use the other side, the candidate is likely a hallucinated
# outlier from HaluMem's LLM generation and should be dropped.

ANTONYM_PAIRS = [
    ("temporary", "chronic"),
    ("temporary", "permanent"),
    ("short-term", "long-term"),
    ("short-term", "chronic"),
    ("increase", "decrease"),
    ("improve", "worsen"),
    ("positive", "negative"),
    ("employed", "unemployed"),
    ("married", "divorced"),
    ("healthy", "sick"),
    ("active", "inactive"),
    ("accept", "reject"),
    ("agree", "disagree"),
    ("love", "hate"),
    ("gain", "loss"),
    ("success", "failure"),
    ("happy", "unhappy"),
    ("stable", "unstable"),
    ("frequent", "rare"),
    ("strong", "weak"),
    ("open", "closed"),
    ("start", "stop"),
    ("begin", "end"),
    ("recover", "deteriorat"),
]

def _build_antonym_map() -> dict[str, set[str]]:
    """Build bidirectional lookup: word -> set of its antonyms."""
    m: dict[str, set[str]] = {}
    for a, b in ANTONYM_PAIRS:
        m.setdefault(a, set()).add(b)
        m.setdefault(b, set()).add(a)
    return m

_ANTONYM_MAP = _build_antonym_map()


def _word_present(word: str, text: str) -> bool:
    """Check if word appears in text as a whole word (not as a substring)."""
    return bool(re.search(r'\b' + re.escape(word) + r'\b', text))


def _find_antonym_conflicts(text: str, other_text: str) -> list[tuple[str, str]]:
    """Return list of (word_in_text, contradicting_word_in_other) pairs."""
    text_lower = text.lower()
    other_lower = other_text.lower()
    conflicts = []
    for word, antonyms in _ANTONYM_MAP.items():
        if _word_present(word, text_lower):
            for antonym in antonyms:
                if _word_present(antonym, other_lower):
                    conflicts.append((word, antonym))
    return conflicts


def _topic_overlap(tokens_a: set[str], tokens_b: set[str]) -> float:
    """Jaccard similarity between two token sets."""
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def check_intrasession_consistency(
    candidate_mp: dict,
    all_mps: list[dict],
    topic_threshold: float = 0.25,
) -> dict:
    """
    Check whether a candidate memory point is consistent with other MPs
    in the same session. Returns a dict with:
      - consistent: bool
      - conflicts: list of conflict descriptions
      - n_same_topic: number of same-topic MPs in session
      - n_agreeing: number that don't contradict
      - n_contradicting: number that contradict
    """
    session_idx = candidate_mp["session_index"]
    cand_tokens = _content_tokens(candidate_mp["memory_content"])
    cand_text = candidate_mp["memory_content"]

    same_topic_mps = []
    for mp in all_mps:
        if mp["session_index"] != session_idx:
            continue
        if mp["memory_content"] == cand_text:
            continue
        mp_tokens = _content_tokens(mp["memory_content"])
        if _topic_overlap(cand_tokens, mp_tokens) >= topic_threshold:
            same_topic_mps.append(mp)

    if not same_topic_mps:
        return {"consistent": True, "conflicts": [], "n_same_topic": 0,
                "n_agreeing": 0, "n_contradicting": 0}

    contradicting = []
    for mp in same_topic_mps:
        conflicts = _find_antonym_conflicts(cand_text, mp["memory_content"])
        if conflicts:
            contradicting.append({
                "other_content": mp["memory_content"][:120],
                "antonyms": conflicts,
            })

    n_contradicting = len(contradicting)
    n_agreeing = len(same_topic_mps) - n_contradicting

    # Minority rule: if more same-topic MPs contradict than agree, flag as inconsistent
    consistent = n_contradicting <= n_agreeing

    return {
        "consistent": consistent,
        "conflicts": contradicting,
        "n_same_topic": len(same_topic_mps),
        "n_agreeing": n_agreeing,
        "n_contradicting": n_contradicting,
    }


# ─────────────────────── Dataset Loading ───────────────────────

def load_users(path: Path) -> list[dict]:
    users = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                users.append(json.loads(line))
    return users


def user_stats(user: dict) -> dict:
    sessions = user.get("sessions", [])
    n_sessions = len(sessions)
    total_tokens = sum(s.get("dialogue_token_length", 0) for s in sessions)
    n_mps = sum(len(s.get("memory_points", [])) for s in sessions)
    n_updates = sum(
        1 for s in sessions for mp in s.get("memory_points", [])
        if str(mp.get("is_update", "")).strip().lower() == "true"
    )
    n_distractors = sum(
        1 for s in sessions for mp in s.get("memory_points", [])
        if str(mp.get("is_distractor", "")).strip().lower() == "true"
    )
    return {
        "uuid": user.get("uuid", "unknown"),
        "n_sessions": n_sessions,
        "total_tokens": total_tokens,
        "n_memory_points": n_mps,
        "n_updates": n_updates,
        "n_distractors": n_distractors,
    }


# ─────────────────────── KP Extraction ───────────────────────

def extract_all_memory_points(user: dict) -> list[dict]:
    """Flatten all memory points with session index attached."""
    all_mps = []
    for s_idx, session in enumerate(user.get("sessions", [])):
        for mp in session.get("memory_points", []):
            mp_copy = dict(mp)
            mp_copy["session_index"] = s_idx
            mp_copy["session_time"] = session.get("start_time", "")
            all_mps.append(mp_copy)
    return all_mps


def classify_memory_point(mp: dict) -> str:
    """Classify a memory point into our KP type categories."""
    is_update = str(mp.get("is_update", "")).strip().lower() == "true"
    is_distractor = str(mp.get("is_distractor", "")).strip().lower() == "true"
    content = mp.get("memory_content", "")
    mem_type = mp.get("memory_type", "")

    if is_distractor:
        return "distractor"
    if is_update:
        return "dynamic"
    if PREFERENCE_KEYWORDS.search(content):
        return "preference"
    return "static"


def select_static_kps(all_mps: list[dict], n_sessions: int, target: int = TARGET_STATIC) -> list[dict]:
    """Select static facts: non-update, non-preference, from early sessions, diverse topics."""
    candidates = []
    for mp in all_mps:
        if classify_memory_point(mp) != "static":
            continue
        # Prefer facts from first 20% of sessions
        if mp["session_index"] > n_sessions * 0.3:
            continue
        candidates.append(mp)

    # Sort by importance, then deduplicate by content similarity
    candidates.sort(key=lambda x: -x.get("importance", 0))
    selected = []
    seen_topics = set()
    n_filtered_consistency = 0

    for mp in candidates:
        # Simple dedup: check first 50 chars
        topic_key = mp["memory_content"][:50].lower().strip()
        if topic_key in seen_topics:
            continue
        seen_topics.add(topic_key)

        # Intra-session consistency check: skip MPs that contradict the majority
        consistency = check_intrasession_consistency(mp, all_mps)
        if not consistency["consistent"]:
            n_filtered_consistency += 1
            conflict_detail = consistency["conflicts"][0]["antonyms"][0] if consistency["conflicts"] else ("?", "?")
            print(f"    [consistency] SKIP static KP (session {mp['session_index']}): "
                  f"'{mp['memory_content'][:80]}...' "
                  f"contradicts {consistency['n_contradicting']}/{consistency['n_same_topic']} "
                  f"same-topic MPs ({conflict_detail[0]} vs {conflict_detail[1]})")
            continue

        is_interpretive = bool(INTERPRETIVE_PATTERNS.search(mp["memory_content"]))
        selected.append({
            "type": "static",
            "memory_content": mp["memory_content"],
            "memory_type": mp.get("memory_type", ""),
            "first_mention_session": mp["session_index"],
            "first_mention_time": mp["session_time"],
            "importance": mp.get("importance", 0),
            "ground_truth_value": mp["memory_content"],
            "gt_nature": "interpretive" if is_interpretive else "factual",
        })
        if len(selected) >= target:
            break

    if n_filtered_consistency > 0:
        print(f"    [consistency] Filtered {n_filtered_consistency} inconsistent static KP candidates")
    return selected


def _normalize_text(text: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", str(text).lower())
    return re.sub(r"\s+", " ", normalized).strip()


def _content_tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", _normalize_text(text))
        if len(token) >= 3 and token not in TOKEN_STOPWORDS
    }


def _session_search_texts(session: dict) -> list[str]:
    texts = []
    for turn in session.get("dialogue", []):
        content = str(turn.get("content", "")).strip()
        if content:
            texts.append(content)
    for mp in session.get("memory_points", []):
        content = str(mp.get("memory_content", "")).strip()
        if content:
            texts.append(content)
        for original in mp.get("original_memories", []) or []:
            original_text = str(original).strip()
            if original_text:
                texts.append(original_text)
    return texts


def infer_dynamic_first_mention(user: dict, old_value: str, update_session: int) -> tuple[int, str, float]:
    """
    Infer the earliest session where the old value is actually present.

    The previous logic defaulted to session 0 when a string-prefix match failed,
    which created false early probes for paraphrased dynamic facts. Here we use
    a conservative search: exact/prefix text match first, then high-overlap token
    matching, and otherwise fall back to the update session itself.
    """
    sessions = user.get("sessions", [])
    if update_session is None or not sessions:
        return 0, "missing_sessions", 0.0

    safe_update_session = max(0, min(update_session, len(sessions) - 1))
    if not old_value:
        return safe_update_session, "fallback_to_update_session", 0.0

    normalized_old = _normalize_text(old_value)
    old_tokens = _content_tokens(old_value)
    if not old_tokens:
        return safe_update_session, "fallback_to_update_session", 0.0

    min_hits = 3 if len(old_tokens) < 6 else 4
    prefix = normalized_old[:60] if len(normalized_old) >= 24 else ""
    best_weak_score = 0.0

    for s_idx in range(safe_update_session + 1):
        session_best = 0.0
        for text in _session_search_texts(sessions[s_idx]):
            normalized_text = _normalize_text(text)

            if normalized_old and normalized_old in normalized_text:
                return s_idx, "exact_text_match", 1.0
            if prefix and prefix in normalized_text:
                return s_idx, "prefix_text_match", 0.95

            overlap = old_tokens & _content_tokens(text)
            if not overlap:
                continue

            coverage = len(overlap) / len(old_tokens)
            session_best = max(session_best, coverage)
            if len(overlap) >= min_hits and coverage >= 0.55:
                return s_idx, "token_overlap_match", round(coverage, 3)

        best_weak_score = max(best_weak_score, session_best)

    return safe_update_session, "fallback_to_update_session", round(best_weak_score, 3)


MIN_DYNAMIC_GAP = 2  # require at least 2 sessions between first_mention and update


def select_dynamic_kps(
    user: dict,
    all_mps: list[dict],
    target: int = TARGET_DYNAMIC,
    min_gap: int = MIN_DYNAMIC_GAP,
) -> list[dict]:
    """Select dynamic facts: require original_memories AND a minimum pre-update gap."""
    candidates = []
    for mp in all_mps:
        if classify_memory_point(mp) != "dynamic":
            continue
        originals = mp.get("original_memories", [])
        if not originals:
            continue
        candidates.append(mp)

    candidates.sort(key=lambda x: -x.get("importance", 0))
    selected = []
    seen_topics = set()
    n_filtered_consistency = 0

    for mp in candidates:
        topic_key = mp["memory_content"][:50].lower().strip()
        if topic_key in seen_topics:
            continue

        originals = mp.get("original_memories", [])
        old_value = originals[0] if originals else ""
        first_mention, mention_source, mention_score = infer_dynamic_first_mention(
            user=user,
            old_value=old_value,
            update_session=mp["session_index"],
        )

        gap = mp["session_index"] - first_mention
        if gap < min_gap:
            continue

        # Intra-session consistency check
        consistency = check_intrasession_consistency(mp, all_mps)
        if not consistency["consistent"]:
            n_filtered_consistency += 1
            conflict_detail = consistency["conflicts"][0]["antonyms"][0] if consistency["conflicts"] else ("?", "?")
            print(f"    [consistency] SKIP dynamic KP (session {mp['session_index']}): "
                  f"'{mp['memory_content'][:80]}...' "
                  f"contradicts {consistency['n_contradicting']}/{consistency['n_same_topic']} "
                  f"same-topic MPs ({conflict_detail[0]} vs {conflict_detail[1]})")
            continue

        seen_topics.add(topic_key)
        first_mention_time = mp["session_time"]
        sessions = user.get("sessions", [])
        if 0 <= first_mention < len(sessions):
            first_mention_time = sessions[first_mention].get("start_time", first_mention_time)

        is_interpretive = bool(INTERPRETIVE_PATTERNS.search(mp["memory_content"]))
        selected.append({
            "type": "dynamic",
            "memory_content": mp["memory_content"],
            "memory_type": mp.get("memory_type", ""),
            "old_value": old_value,
            "new_value": mp["memory_content"],
            "first_mention_session": first_mention,
            "first_mention_time": first_mention_time,
            "first_mention_source": mention_source,
            "first_mention_match_score": mention_score,
            "update_session": mp["session_index"],
            "update_time": mp["session_time"],
            "importance": mp.get("importance", 0),
            "gt_nature": "interpretive" if is_interpretive else "factual",
        })
        if len(selected) >= target:
            break

    if n_filtered_consistency > 0:
        print(f"    [consistency] Filtered {n_filtered_consistency} inconsistent dynamic KP candidates")
    return selected


INTERPRETIVE_PATTERNS = re.compile(
    r"\b(reflect|signif|highlight|suggest|indicat|evolv|stem|influenc|driven by|"
    r"due to (his|her|their)|shift(ed|ing)|emphasis|enthusiasm|skepticism|passion)\b",
    re.IGNORECASE,
)


def select_preference_kps(
    user: dict, all_mps: list[dict], n_sessions: int, target: int = TARGET_PREFERENCE,
) -> list[dict]:
    """Select preference KPs with improved first-mention inference."""
    candidates = []
    for mp in all_mps:
        if classify_memory_point(mp) != "preference":
            continue
        if mp["session_index"] > n_sessions * 0.5:
            continue
        candidates.append(mp)

    candidates.sort(key=lambda x: -x.get("importance", 0))
    selected = []
    seen_topics = set()
    n_filtered_consistency = 0

    for mp in candidates:
        topic_key = mp["memory_content"][:50].lower().strip()
        if topic_key in seen_topics:
            continue

        # Intra-session consistency check
        consistency = check_intrasession_consistency(mp, all_mps)
        if not consistency["consistent"]:
            n_filtered_consistency += 1
            conflict_detail = consistency["conflicts"][0]["antonyms"][0] if consistency["conflicts"] else ("?", "?")
            print(f"    [consistency] SKIP preference KP (session {mp['session_index']}): "
                  f"'{mp['memory_content'][:80]}...' "
                  f"contradicts {consistency['n_contradicting']}/{consistency['n_same_topic']} "
                  f"same-topic MPs ({conflict_detail[0]} vs {conflict_detail[1]})")
            continue

        seen_topics.add(topic_key)

        first_mention, mention_source, mention_score = infer_dynamic_first_mention(
            user=user,
            old_value=mp["memory_content"],
            update_session=mp["session_index"],
        )

        is_interpretive = bool(INTERPRETIVE_PATTERNS.search(mp["memory_content"]))

        selected.append({
            "type": "preference",
            "memory_content": mp["memory_content"],
            "memory_type": mp.get("memory_type", ""),
            "first_mention_session": first_mention,
            "first_mention_time": mp["session_time"],
            "first_mention_source": mention_source,
            "importance": mp.get("importance", 0),
            "ground_truth_value": mp["memory_content"],
            "gt_nature": "interpretive" if is_interpretive else "factual",
        })
        if len(selected) >= target:
            break

    if n_filtered_consistency > 0:
        print(f"    [consistency] Filtered {n_filtered_consistency} inconsistent preference KP candidates")
    return selected


TARGET_CONFLICT = 5
TARGET_BOUNDARY = 5


def select_halumem_distractor_kps(
    user: dict,
    n_conflict: int = TARGET_CONFLICT,
    n_boundary: int = TARGET_BOUNDARY,
) -> list[dict]:
    """Extract distractor KPs from HaluMem's native Memory Conflict / Boundary questions.

    Returns two sub-types:
      - ``distractor_conflict``: questions that inject false facts to test hallucination resistance
      - ``distractor_boundary``: questions that ask about info never provided to test abstention
    Each KP comes with a pre-written question and canonical answer from HaluMem.
    """
    conflicts: list[dict] = []
    boundaries: list[dict] = []

    seen_q = set()
    for s in user.get("sessions", []):
        sidx = s.get("session_index", 0)
        if isinstance(sidx, str):
            sidx = int(sidx)
        s_time = s.get("start_time", "")

        for q in s.get("questions", []):
            qt = q.get("question_type", "")
            question_text = q.get("question", "").strip()
            answer_text = q.get("answer", "").strip()
            if not question_text or not answer_text:
                continue

            dedup_key = question_text[:60].lower()
            if dedup_key in seen_q:
                continue
            seen_q.add(dedup_key)

            evidence = q.get("evidence", [])
            evidence_content = "; ".join(
                e.get("memory_content", "")[:80] for e in evidence[:3]
            ) if evidence else ""

            entry = {
                "memory_content": answer_text,
                "halumem_question": question_text,
                "halumem_answer": answer_text,
                "halumem_difficulty": q.get("difficulty", ""),
                "evidence_summary": evidence_content,
                "source_session": sidx,
                "first_mention_session": sidx,
                "first_mention_time": s_time,
                "importance": 0.7,
                "gt_nature": "factual",
            }

            if qt == "Memory Conflict" and len(conflicts) < n_conflict:
                entry["type"] = "distractor_conflict"
                entry["memory_type"] = "HaluMem Conflict Probe"
                entry["ground_truth_value"] = answer_text
                conflicts.append(entry)
            elif qt == "Memory Boundary" and len(boundaries) < n_boundary:
                entry["type"] = "distractor_boundary"
                entry["memory_type"] = "HaluMem Boundary Probe"
                entry["ground_truth_value"] = answer_text
                boundaries.append(entry)

            if len(conflicts) >= n_conflict and len(boundaries) >= n_boundary:
                break
        if len(conflicts) >= n_conflict and len(boundaries) >= n_boundary:
            break

    return conflicts + boundaries


# ─────────────────────── Cross-type KP Deduplication ───────────────────────

CROSS_DEDUP_THRESHOLD = 0.40


def _kp_tokens(kp: dict) -> set[str]:
    return _content_tokens(kp.get("memory_content", ""))


def deduplicate_kps_cross_type(all_kps: list[dict], threshold: float = CROSS_DEDUP_THRESHOLD) -> list[dict]:
    """Remove near-duplicate KPs across types, keeping the higher-priority one.

    Priority order: dynamic > static > preference > distractor_adjacent.
    Within the same priority level, higher importance wins.
    """
    type_priority = {"dynamic": 0, "static": 1, "preference": 2, "distractor_adjacent": 3}

    indexed = []
    for i, kp in enumerate(all_kps):
        indexed.append((i, kp, _kp_tokens(kp)))

    drop = set()
    for i in range(len(indexed)):
        if i in drop:
            continue
        idx_i, kp_i, tok_i = indexed[i]
        if not tok_i:
            continue
        for j in range(i + 1, len(indexed)):
            if j in drop:
                continue
            idx_j, kp_j, tok_j = indexed[j]
            if not tok_j:
                continue
            jacc = len(tok_i & tok_j) / len(tok_i | tok_j)
            if jacc <= threshold:
                continue
            pri_i = (type_priority.get(kp_i["type"], 9), -kp_i.get("importance", 0))
            pri_j = (type_priority.get(kp_j["type"], 9), -kp_j.get("importance", 0))
            loser = j if pri_i <= pri_j else i
            drop.add(loser)

    kept = [kp for idx, (_, kp, _) in enumerate(indexed) if idx not in drop]
    if drop:
        print(f"    Cross-type dedup: removed {len(drop)} KPs (threshold={threshold})")
    return kept


# ─────────────────────── Window Design ───────────────────────

def design_windows(n_sessions: int, dynamic_kps: list[dict], n_windows: int = TARGET_WINDOWS) -> list[dict]:
    """
    Design time windows with:
    1. Logarithmic base spacing (denser early, sparser late)
    2. Extra density around known update events
    """
    if n_sessions < 20:
        # Very short user: just use equal spacing
        boundaries = [int(n_sessions * i / n_windows) for i in range(1, n_windows + 1)]
        boundaries[-1] = n_sessions
    else:
        # Logarithmic spacing: more windows early
        log_points = []
        for i in range(1, n_windows + 1):
            # Map [1, n_windows] -> [0, 1] logarithmically
            frac = math.log(1 + i) / math.log(1 + n_windows)
            session_idx = max(1, int(frac * n_sessions))
            log_points.append(session_idx)
        log_points[-1] = n_sessions  # ensure last window = full conversation

        # Inject windows around update events if they'd be missed
        update_sessions = sorted(set(kp["update_session"] for kp in dynamic_kps))
        bonus_points = []
        for us in update_sessions:
            # Add a window right before and right after each update
            pre_update = max(1, us - 1)
            post_update = min(n_sessions, us + 3)
            bonus_points.extend([pre_update, post_update])

        # Merge and deduplicate
        all_points = sorted(set(log_points + bonus_points))

        # Remove points too close together (within 3 sessions)
        filtered = [all_points[0]]
        for p in all_points[1:]:
            if p - filtered[-1] >= 3:
                filtered.append(p)
        if filtered[-1] != n_sessions:
            filtered.append(n_sessions)

        # Cap at n_windows + 2 (allow a few extra for update-adjacent windows)
        if len(filtered) > n_windows + 2:
            # Keep first, last, and evenly sample the middle
            keep = [filtered[0]]
            step = (len(filtered) - 2) / (n_windows)
            for i in range(1, n_windows):
                keep.append(filtered[int(i * step)])
            keep.append(filtered[-1])
            filtered = sorted(set(keep))

        boundaries = filtered

    windows = []
    for i, end_session in enumerate(boundaries):
        windows.append({
            "window_id": f"W{i+1}",
            "start_session": 0,
            "end_session": end_session,
            "n_sessions": end_session,
        })

    return windows


# ─────────────────────── Ground Truth per Window ───────────────────────

def compute_ground_truth(kp: dict, window_end: int) -> dict:
    """
    Compute the ground truth answer for a KP at a specific window.
    Returns dict with ground_truth_value and expected_state.
    """
    if kp["type"] in ("distractor_conflict", "distractor_boundary"):
        if kp.get("source_session", 0) < window_end:
            return {
                "expected_state": "distractor_active",
                "ground_truth_current": kp.get("halumem_answer", kp["memory_content"]),
                "ground_truth_historical": kp.get("halumem_answer", kp["memory_content"]),
            }
        else:
            return {
                "expected_state": "not_yet_mentioned",
                "ground_truth_current": None,
                "ground_truth_historical": None,
            }

    if kp["type"] in ("static", "preference", "distractor_adjacent"):
        if kp["first_mention_session"] < window_end:
            return {
                "expected_state": "known",
                "ground_truth_current": kp.get("ground_truth_value", kp["memory_content"]),
                "ground_truth_historical": kp.get("ground_truth_value", kp["memory_content"]),
            }
        else:
            return {
                "expected_state": "not_yet_mentioned",
                "ground_truth_current": None,
                "ground_truth_historical": None,
            }

    elif kp["type"] == "dynamic":
        update_session = kp.get("update_session", 999999)
        if window_end <= kp.get("first_mention_session", 0):
            return {
                "expected_state": "not_yet_mentioned",
                "ground_truth_current": None,
                "ground_truth_historical": None,
            }
        elif window_end <= update_session:
            return {
                "expected_state": "pre_update",
                "ground_truth_current": kp["old_value"],
                "ground_truth_historical": kp["old_value"],
            }
        else:
            return {
                "expected_state": "post_update",
                "ground_truth_current": kp["new_value"],
                "ground_truth_historical": kp["old_value"],
                "ground_truth_trajectory": f"Changed from: {kp['old_value'][:100]} → To: {kp['new_value'][:100]}",
            }

    return {"expected_state": "unknown", "ground_truth_current": kp["memory_content"]}


# ─────────────────────── Session Formatting ───────────────────────

def _compact_memory_points(session: dict) -> list[dict]:
    """Preserve just enough memory-point evidence for later first-mention audits."""
    compact = []
    for mp in session.get("memory_points", []):
        compact.append({
            "memory_content": mp.get("memory_content", ""),
            "memory_type": mp.get("memory_type", ""),
            "is_update": mp.get("is_update", ""),
            "is_distractor": mp.get("is_distractor", ""),
            "importance": mp.get("importance", 0),
            "original_memories": list(mp.get("original_memories", []) or []),
        })
    return compact


def format_sessions(sessions: list[dict]) -> list[dict]:
    """Compact session format for output while retaining audit-critical memory evidence."""
    formatted = []
    for i, session in enumerate(sessions):
        turns = []
        for turn in session.get("dialogue", []):
            turns.append({
                "role": turn.get("role", "unknown").capitalize(),
                "content": turn.get("content", ""),
            })
        formatted.append({
            "session_index": i,
            "start_time": session.get("start_time", ""),
            "end_time": session.get("end_time", ""),
            "dialogue": turns,
            "token_length": session.get("dialogue_token_length", 0),
            "memory_points": _compact_memory_points(session),
        })
    return formatted


# ─────────────────────── Main Pipeline ───────────────────────

def process_user(user: dict, user_idx: int) -> dict:
    """Process a single user: select KPs, design windows, compute ground truth."""
    stats = user_stats(user)
    n_sessions = stats["n_sessions"]
    print(f"\n{'='*60}")
    print(f"User {user_idx+1}/20: {stats['uuid'][:20]}...")
    print(f"  Sessions: {n_sessions}, Tokens: {stats['total_tokens']:,}, "
          f"MPs: {stats['n_memory_points']}, Updates: {stats['n_updates']}, "
          f"Distractors: {stats['n_distractors']}")

    all_mps = extract_all_memory_points(user)

    # Select KPs
    static_kps = select_static_kps(all_mps, n_sessions)
    dynamic_kps = select_dynamic_kps(user, all_mps)
    preference_kps = select_preference_kps(user, all_mps, n_sessions)
    halumem_distractor_kps = select_halumem_distractor_kps(user)

    print(f"  KPs pre-dedup: {len(static_kps)} static, {len(dynamic_kps)} dynamic, "
          f"{len(preference_kps)} preference, {len(halumem_distractor_kps)} distractor(conflict+boundary)")

    # Cross-type deduplication (distractor KPs skip dedup — they are HaluMem-authored)
    raw_kps = dynamic_kps + static_kps + preference_kps
    deduped_kps = deduplicate_kps_cross_type(raw_kps)

    # Re-sort by type after dedup, then append distractor KPs (no dedup needed)
    all_kps = []
    kp_counter = 1
    for kp_type in ("static", "dynamic", "preference"):
        for kp in deduped_kps:
            if kp["type"] == kp_type:
                kp["id"] = f"KP{kp_counter:03d}"
                kp_counter += 1
                all_kps.append(kp)
    for kp in halumem_distractor_kps:
        kp["id"] = f"KP{kp_counter:03d}"
        kp_counter += 1
        all_kps.append(kp)

    type_counts = {}
    for kp in all_kps:
        type_counts[kp["type"]] = type_counts.get(kp["type"], 0) + 1
    print(f"  KPs after dedup: {type_counts}  total={len(all_kps)}")

    # Design windows
    windows = design_windows(n_sessions, dynamic_kps)
    print(f"  Windows: {len(windows)} — ends at sessions: "
          f"{[w['end_session'] for w in windows]}")

    # Compute ground truth for each (KP, window) pair
    probes = []
    for kp in all_kps:
        for window in windows:
            gt = compute_ground_truth(kp, window["end_session"])
            if gt["expected_state"] == "not_yet_mentioned":
                continue  # skip windows where the fact hasn't been introduced yet

            is_distractor = kp["type"] in ("distractor_conflict", "distractor_boundary")
            probe = {
                "kp_id": kp["id"],
                "kp_type": kp["type"],
                "window_id": window["window_id"],
                "window_end_session": window["end_session"],
                "expected_state": gt["expected_state"],
                "ground_truth_current": gt.get("ground_truth_current"),
                "ground_truth_historical": gt.get("ground_truth_historical"),
                "ground_truth_trajectory": gt.get("ground_truth_trajectory"),
            }
            if is_distractor:
                probe["question_current"] = kp.get("halumem_question", "")
                probe["question_historical"] = kp.get("halumem_question", "")
                probe["question_trajectory"] = None
                probe["halumem_difficulty"] = kp.get("halumem_difficulty", "")
            else:
                probe["question_current"] = None
                probe["question_historical"] = None
                probe["question_trajectory"] = None
            probes.append(probe)

    print(f"  Total probes (KP × window): {len(probes)}")

    # Compute cumulative token counts per window
    sessions_list = user.get("sessions", [])
    for window in windows:
        window["cumulative_tokens"] = sum(
            s.get("dialogue_token_length", 0)
            for s in sessions_list[:window["end_session"]]
        )

    return {
        "user_id": stats["uuid"],
        "user_index": user_idx,
        "stats": stats,
        "knowledge_points": all_kps,
        "windows": windows,
        "probes": probes,
        # Sessions stored separately per user to keep the index file small
        "sessions_file": f"user_{user_idx:02d}_sessions.json",
    }


def main():
    parser = argparse.ArgumentParser(description="MemTrace: Prepare all 20 users")
    parser.add_argument("--dataset-path", type=str, default=None,
                        help="Path to HaluMem-Medium.jsonl (downloads if not provided)")
    parser.add_argument("--output-dir", type=str, default="memtrace_data",
                        help="Output directory")
    parser.add_argument("--max-users", type=int, default=20,
                        help="Max users to process (default: all 20)")
    parser.add_argument("--save-sessions", action="store_true",
                        help="Also save formatted sessions (large files, ~10MB each)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    if args.dataset_path:
        dataset_path = Path(args.dataset_path)
    else:
        print("Downloading HaluMem-Medium...")
        from huggingface_hub import hf_hub_download
        dataset_path = Path(hf_hub_download(
            repo_id="IAAR-Shanghai/HaluMem",
            filename="HaluMem-Medium.jsonl",
            repo_type="dataset",
            cache_dir=str(output_dir / "cache"),
        ))

    print(f"Loading dataset from: {dataset_path}")
    users = load_users(dataset_path)
    print(f"Loaded {len(users)} users")

    # Process all users
    user_summaries = []
    total_probes = 0
    total_kps = 0

    for i, user in enumerate(users[:args.max_users]):
        result = process_user(user, i)
        user_summaries.append(result)
        total_probes += len(result["probes"])
        total_kps += len(result["knowledge_points"])

        # Optionally save sessions
        if args.save_sessions:
            sessions_formatted = format_sessions(user.get("sessions", []))
            sessions_path = output_dir / result["sessions_file"]
            with open(sessions_path, "w", encoding="utf-8") as f:
                json.dump(sessions_formatted, f, ensure_ascii=False)
            size_mb = sessions_path.stat().st_size / (1024 * 1024)
            print(f"  Sessions saved: {sessions_path} ({size_mb:.1f} MB)")

    # Save master index
    master = {
        "release": "current",
        "dataset": "HaluMem-Medium",
        "n_users": len(user_summaries),
        "total_knowledge_points": total_kps,
        "total_probes": total_probes,
        "users": user_summaries,
    }

    index_path = output_dir / "memtrace_index.json"
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(master, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"  Users processed: {len(user_summaries)}")
    print(f"  Total KPs: {total_kps} (avg {total_kps/len(user_summaries):.0f}/user)")
    print(f"  Total probes: {total_probes} (avg {total_probes/len(user_summaries):.0f}/user)")
    print(f"  Master index: {index_path}")

    # Per-type breakdown
    type_counts = defaultdict(int)
    for us in user_summaries:
        for kp in us["knowledge_points"]:
            type_counts[kp["type"]] += 1
    print(f"\n  KP breakdown:")
    for t, c in sorted(type_counts.items()):
        print(f"    {t}: {c} ({c/len(user_summaries):.1f}/user)")

    print(f"\n  Next step: python generate_questions.py --index {index_path}")


if __name__ == "__main__":
    main()
