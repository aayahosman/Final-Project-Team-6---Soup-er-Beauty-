"""
Pedagogical Inter-Rater Reliability (IRR) & LLM Validation Report
=================================================================
Reads all student-exported CSVs (`coded_*.csv`) and compares them against:
  1. Each other (Pairwise Cohen's kappa on 30-item overlap blocks + Team Krippendorff's alpha on all 90 items)
  2. Qwen2.5-14B's automated labels (Individual Cohen's kappa, % Agreement, Precision, Recall, F1)
  3. Specific posts where students disagreed with each other or with Qwen (with text & student notes)
"""

import glob
import os
import textwrap
import numpy as np
import pandas as pd

# ==============================================================================
# 1. FILE PATHS & PROJECT DEFINITIONS
# ==============================================================================
PROJECT_DIR = "/Users/Kelly/cs315/Final-Project-Team-6---Soup-er-Beauty-"
IRR_DIR = os.path.join(PROJECT_DIR, "irr")
SUBMISSIONS_DIR = os.path.join(IRR_DIR, "submissions")

ANSWER_KEY_PATH = os.path.join(IRR_DIR, "irr_answer_key_90.csv")
SMOKE_AUDIT_PATH = os.path.join(IRR_DIR, "smoke_test_1000_audit.csv")

TEAM_TITLES = {
    "project3_male_success": "TEAM 3: Traditionally Successful Male Characters",
    "project4_women_tropes": "TEAM 4: Women Character Tropes (Cinderella to Amazon)",
    "project5_feminism": "TEAM 5: Feminist Themes & Gender Roles",
    "project6_beauty_standards": "TEAM 6: Beauty Standards & Physical Appearance",
}

QUESTION_LABELS = {
    "project3_male_success": (
        "Q1: Male Character or Male Trope Present",
        "Q2: Wealth / Chaebol / Career Success Theme",
    ),
    "project4_women_tropes": (
        "Q1: Female Character or Female Trope Present",
        "Q2: Cinderella or Strong/Independent Woman Trope",
    ),
    "project5_feminism": (
        "Q1: Any Fictional Character or Trope Present",
        "Q2: Feminism / Patriarchy / Gender Roles Theme",
    ),
    "project6_beauty_standards": (
        "Q1: Any Fictional Character or Trope Present",
        "Q2: Beauty Standards / Appearance Theme",
    ),
}


# ==============================================================================
# 2. TRANSPARENT IRR MATH FUNCTIONS (NO BLACK-BOX LIBRARIES NEEDED)
# ==============================================================================
def compute_pairwise_cohens_kappa(y_a: np.ndarray, y_b: np.ndarray) -> dict:
    """
    Computes Cohen's kappa for two binary (0/1) raters on the same N items:
        kappa = (P_observed - P_chance) / (1 - P_chance)
    """
    n = len(y_a)
    both_yes = int(np.sum((y_a == 1) & (y_b == 1)))
    both_no = int(np.sum((y_a == 0) & (y_b == 0)))
    a_yes_b_no = int(np.sum((y_a == 1) & (y_b == 0)))
    a_no_b_yes = int(np.sum((y_a == 0) & (y_b == 1)))

    # 1. Observed agreement: fraction of items where both raters gave the same label
    p_observed = (both_yes + both_no) / n

    # 2. Expected chance agreement: probability both say Yes by chance + both say No by chance
    p_a_yes = (both_yes + a_yes_b_no) / n
    p_b_yes = (both_yes + a_no_b_yes) / n
    p_a_no = 1.0 - p_a_yes
    p_b_no = 1.0 - p_b_yes
    p_chance = (p_a_yes * p_b_yes) + (p_a_no * p_b_no)

    kappa = (p_observed - p_chance) / (1.0 - p_chance) if p_chance < 1.0 else 1.0

    return {
        "n": n,
        "both_yes": both_yes,
        "both_no": both_no,
        "a_yes_b_no": a_yes_b_no,
        "a_no_b_yes": a_no_b_yes,
        "pct_agree": p_observed * 100.0,
        "p_chance": p_chance * 100.0,
        "kappa": kappa,
    }


def compute_krippendorffs_alpha(rating_matrix: np.ndarray) -> float:
    """
    Computes nominal Krippendorff's alpha for an (N_items x N_raters) table
    containing 0, 1, and NaN (for items not assigned to a given rater):
        alpha = 1 - (D_observed / D_expected)
    """
    n_items, _ = rating_matrix.shape
    observed_disagreement_sum = 0.0
    weighted_units = 0.0
    total_zeros = 0.0
    total_ones = 0.0

    for i in range(n_items):
        valid_votes = rating_matrix[i, ~np.isnan(rating_matrix[i])]
        m_i = len(valid_votes)
        if m_i < 2:
            continue  # Need at least 2 coders on an item to measure agreement

        n1 = float(np.sum(valid_votes == 1))
        n0 = float(np.sum(valid_votes == 0))
        total_ones += n1
        total_zeros += n0

        # Disagreement within item i: 2 * n0 * n1 / (m_i - 1)
        observed_disagreement_sum += (2.0 * n0 * n1) / (m_i - 1.0)
        weighted_units += m_i

    total_votes = total_zeros + total_ones
    if total_votes <= 1 or weighted_units == 0:
        return float("nan")

    d_observed = observed_disagreement_sum / weighted_units
    d_expected = (2.0 * total_zeros * total_ones) / (total_votes * (total_votes - 1.0))

    return 1.0 - (d_observed / d_expected) if d_expected > 0 else 1.0


def compute_vs_qwen_metrics(human_votes: np.ndarray, qwen_votes: np.ndarray) -> dict:
    """Compares one student's 0/1 labels against Qwen's 0/1 labels."""
    stats = compute_pairwise_cohens_kappa(human_votes, qwen_votes)
    tp = stats["both_yes"]
    fp = stats["a_yes_b_no"]  # Student said Yes, Qwen said No
    fn = stats["a_no_b_yes"]  # Student said No, Qwen said Yes

    # Treating human student as ground truth: how accurate is Qwen?
    qwen_precision = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    qwen_recall = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    qwen_f1 = (
        2 * qwen_precision * qwen_recall / (qwen_precision + qwen_recall)
        if (qwen_precision + qwen_recall) > 0
        else 0.0
    )

    stats.update({
        "qwen_precision": qwen_precision * 100.0,
        "qwen_recall": qwen_recall * 100.0,
        "qwen_f1": qwen_f1 * 100.0,
    })
    return stats


def interpret_kappa(k: float) -> str:
    if np.isnan(k):
        return "N/A"
    if k >= 0.81:
        return "Almost Perfect"
    if k >= 0.61:
        return "Substantial"
    if k >= 0.41:
        return "Moderate"
    if k >= 0.21:
        return "Fair"
    return "Slight / Poor"


# ==============================================================================
# 3. LOAD ANSWER KEY, POST TEXTS & STUDENT CSV SUBMISSIONS
# ==============================================================================
def derive_qwen_ground_truth(key_df: pd.DataFrame) -> pd.DataFrame:
    """Reconstructs Qwen's binary Q1 and Q2 labels for each project team."""
    df = key_df.copy()
    q1_list, q2_list = [], []

    for _, row in df.iterrows():
        team = row["team"]
        tags = str(row["thematic_tags"])
        has_male = bool(row["discusses_male_character_or_trope"])
        has_female = bool(row["discusses_female_character_or_trope"])

        if team == "project3_male_success":
            q1_list.append(int(has_male))
            q2_list.append(int("wealth_chaebol_success" in tags))
        elif team == "project4_women_tropes":
            q1_list.append(int(has_female))
            q2_list.append(int(("cinderella_poor_to_rich" in tags) or ("strong_independent_woman" in tags)))
        elif team == "project5_feminism":
            q1_list.append(int(has_male or has_female))
            q2_list.append(int("feminism_gender_roles" in tags))
        elif team == "project6_beauty_standards":
            q1_list.append(int(has_male or has_female))
            q2_list.append(int("beauty_standards_appearance" in tags))
        else:
            q1_list.append(0)
            q2_list.append(0)

    df["qwen_q1"] = q1_list
    df["qwen_q2"] = q2_list
    return df


def load_all_student_files() -> pd.DataFrame:
    csv_files = sorted(glob.glob(os.path.join(SUBMISSIONS_DIR, "coded_*.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"No student files matching 'coded_*.csv' found in:\n  {SUBMISSIONS_DIR}\n"
            "Make sure students placed their exported CSVs inside that folder."
        )

    frames = []
    for path in csv_files:
        part = pd.read_csv(path)
        part["source_file"] = os.path.basename(path)
        frames.append(part)

    combined = pd.concat(frames, ignore_index=True)
    combined["coder_id"] = combined["coder_id"].astype(str).str.strip()
    combined["team"] = combined["team"].astype(str).str.strip()
    combined["doc_id"] = combined["doc_id"].astype(str).str.strip()

    # Build a clean display label per student (e.g. "Alice (coder1)")
    if "assigned_slot" in combined.columns:
        combined["coder_label"] = combined.apply(
            lambda r: f"{r['coder_id']} ({r['assigned_slot']})"
            if pd.notna(r["assigned_slot"]) and str(r["assigned_slot"]).strip()
            else r["coder_id"],
            axis=1,
        )
    else:
        combined["coder_label"] = combined["coder_id"]

    return combined


# ==============================================================================
# 4. MAIN REPORT PRINTER
# ==============================================================================
def main():
    key_df = derive_qwen_ground_truth(pd.read_csv(ANSWER_KEY_PATH))

    # Attach full target_text & context_block from the 1,000-row smoke audit for readable examples
    if os.path.exists(SMOKE_AUDIT_PATH):
        text_lookup = (
            pd.read_csv(SMOKE_AUDIT_PATH)[["doc_id", "context_block", "target_text"]]
            .drop_duplicates("doc_id")
        )
        key_df = key_df.merge(text_lookup, on="doc_id", how="left")
    else:
        key_df["context_block"] = ""
        key_df["target_text"] = "(Full post text unavailable — smoke_test_1000_audit.csv not found)"

    subs_df = load_all_student_files()

    print("=" * 88)
    print("K-DRAMA COMPUTATIONAL RESEARCH — STUDENT IRR & QWEN VALIDATION REPORT")
    print("=" * 88)
    print("How to read these scores:")
    print("  • Raw % Agreement : Percentage of shared posts where two raters chose the exact same label.")
    print("  • Cohen's kappa (κ): Agreement corrected for random guessing (-1 to +1; >0.60 is Substantial).")
    print("  • Krippendorff α  : Team-wide reliability across all 90 staggered items (handles partial overlap).")
    print("=" * 88)

    for team_key, team_title in TEAM_TITLES.items():
        t_key = key_df[key_df["team"] == team_key].copy().reset_index(drop=True)
        t_subs = subs_df[subs_df["team"] == team_key].copy()

        print(f"\n\n{'#' * 88}")
        print(f"  {team_title}")
        print(f"{'#' * 88}")

        if t_subs.empty:
            print("  [No student CSVs submitted for this team yet.]")
            continue

        coders = sorted(t_subs["coder_label"].unique())
        print(f"  Submitted Coders ({len(coders)}): {', '.join(coders)}")

        q1_title, q2_title = QUESTION_LABELS[team_key]

        for q_col, qwen_col, q_heading in [
            ("q1_char_or_trope", "qwen_q1", q1_title),
            ("q2_project_theme", "qwen_q2", q2_title),
        ]:
            print(f"\n  ------------------------------------------------------------------------------------")
            print(f"  {q_heading}")
            print(f"  ------------------------------------------------------------------------------------")

            # Build (90 items x N_coders) matrix aligned to the team's 90 doc_ids
            piv = (
                t_subs.pivot_table(index="doc_id", columns="coder_label", values=q_col, aggfunc="first")
                .reindex(t_key["doc_id"])
            )

            # A. Team-wide Krippendorff's alpha
            alpha = compute_krippendorffs_alpha(piv.to_numpy(dtype=float))
            print(f"\n  [1] TEAM-WIDE RELIABILITY (All 90 staggered posts)")
            print(f"      Krippendorff's α = {alpha:.3f}  ({interpret_kappa(alpha)})")

            # B. Pairwise Student-vs-Student IRR (on each 30-item shared block)
            print(f"\n  [2] PAIRWISE STUDENT-VS-STUDENT AGREEMENT (30-post shared blocks)")
            for i in range(len(coders)):
                for j in range(i + 1, len(coders)):
                    c_a, c_b = coders[i], coders[j]
                    shared = piv[[c_a, c_b]].dropna()
                    if shared.empty:
                        print(f"      • {c_a} vs. {c_b}: No overlapping posts found.")
                        continue

                    # Identify which block(s) they overlapped on
                    shared_blocks = sorted(t_key[t_key["doc_id"].isin(shared.index)]["block"].unique())
                    res = compute_pairwise_cohens_kappa(
                        shared[c_a].astype(int).to_numpy(),
                        shared[c_b].astype(int).to_numpy(),
                    )
                    print(
                        f"      • {c_a} vs. {c_b} [Block {'+'.join(shared_blocks)}, N={res['n']}]:\n"
                        f"          Cohen's κ = {res['kappa']:.3f} ({interpret_kappa(res['kappa'])})  |  "
                        f"Raw Agreement = {res['pct_agree']:.1f}% (Chance = {res['p_chance']:.1f}%)\n"
                        f"          Breakdown -> Both Yes: {res['both_yes']}, Both No: {res['both_no']}, "
                        f"{c_a} Yes / {c_b} No: {res['a_yes_b_no']}, {c_a} No / {c_b} Yes: {res['a_no_b_yes']}"
                    )

            # C. Each Student vs. Qwen2.5-14B (on all 60 posts each student coded)
            print(f"\n  [3] EACH STUDENT VS. QWEN LLM (60 posts per student)")
            qwen_series = t_key.set_index("doc_id")[qwen_col]
            for c in coders:
                c_valid = piv[c].dropna()
                aligned_qwen = qwen_series.loc[c_valid.index].astype(int).to_numpy()
                human_vec = c_valid.astype(int).to_numpy()
                qres = compute_vs_qwen_metrics(human_vec, aligned_qwen)
                print(
                    f"      • {c} vs. Qwen [N={qres['n']}]:\n"
                    f"          Cohen's κ = {qres['kappa']:.3f} ({interpret_kappa(qres['kappa'])})  |  "
                    f"Raw Agreement = {qres['pct_agree']:.1f}%\n"
                    f"          Breakdown -> Both Yes: {qres['both_yes']}, Both No: {qres['both_no']}, "
                    f"Student Yes / Qwen No: {qres['a_yes_b_no']}, Student No / Qwen Yes: {qres['a_no_b_yes']}\n"
                    f"          Qwen vs. this student -> Precision: {qres['qwen_precision']:.1f}%, "
                    f"Recall: {qres['qwen_recall']:.1f}%, F1: {qres['qwen_f1']:.1f}%"
                )

        # ======================================================================
        # D. CONCRETE DISAGREEMENT EXAMPLES FOR TEAM DISCUSSION
        # ======================================================================
        print(f"\n  ------------------------------------------------------------------------------------")
        print(f"  [4] SPECIFIC POSTS WHERE CODERS DISAGREED (FOR TEAM CALIBRATION)")
        print(f"  ------------------------------------------------------------------------------------")

        p1 = t_subs.pivot_table(index="doc_id", columns="coder_label", values="q1_char_or_trope", aggfunc="first").reindex(t_key["doc_id"])
        p2 = t_subs.pivot_table(index="doc_id", columns="coder_label", values="q2_project_theme", aggfunc="first").reindex(t_key["doc_id"])

        # Collect student notes per doc_id
        notes_map = {}
        if "coder_note" in t_subs.columns:
            for _, r in t_subs[t_subs["coder_note"].notna() & (t_subs["coder_note"].astype(str).str.strip() != "")].iterrows():
                notes_map.setdefault(r["doc_id"], []).append(f"{r['coder_label']}: \"{r['coder_note']}\"")

        student_disagreements = []
        qwen_disagreements = []

        for idx, row in t_key.iterrows():
            did = row["doc_id"]
            v1 = p1.loc[did].dropna().astype(int).to_dict()
            v2 = p2.loc[did].dropna().astype(int).to_dict()

            # Check if two students disagreed with EACH OTHER on Q1 or Q2
            q1_split = len(set(v1.values())) > 1
            q2_split = len(set(v2.values())) > 1

            # Check if students agreed with each other, but disagreed with QWEN
            q1_vs_qwen = (len(set(v1.values())) == 1) and (list(v1.values())[0] != int(row["qwen_q1"]))
            q2_vs_qwen = (len(set(v2.values())) == 1) and (list(v2.values())[0] != int(row["qwen_q2"]))

            entry = {
                "doc_id": did,
                "block": row["block"],
                "subreddit": row["subreddit"],
                "doc_type": row["doc_type"],
                "q1_split": q1_split,
                "q2_split": q2_split,
                "v1": v1,
                "v2": v2,
                "qwen_q1": int(row["qwen_q1"]),
                "qwen_q2": int(row["qwen_q2"]),
                "male_labels": row["male_labels"],
                "female_labels": row["female_labels"],
                "thematic_tags": row["thematic_tags"],
                "target_text": str(row["target_text"]).replace("\n", " "),
                "notes": notes_map.get(did, []),
            }

            if q1_split or q2_split:
                student_disagreements.append(entry)
            elif q1_vs_qwen or q2_vs_qwen:
                qwen_disagreements.append(entry)

        print(f"\n  A. Student-vs-Student Disagreements: {len(student_disagreements)} of 90 posts")
        for item in student_disagreements[:8]:
            which = []
            if item["q1_split"]:
                which.append("Q1 (Character/Trope)")
            if item["q2_split"]:
                which.append("Q2 (Project Theme)")
            v1_str = ", ".join(f"{k}={v}" for k, v in item["v1"].items())
            v2_str = ", ".join(f"{k}={v}" for k, v in item["v2"].items())
            snippet = textwrap.shorten(item["target_text"], width=180, placeholder="...")

            print(f"\n     • Post [{item['doc_id']}] (Block {item['block']} | r/{item['subreddit']} {item['doc_type']}) — Split on {' & '.join(which)}")
            print(f"       Q1 Votes: {v1_str}  (Qwen={item['qwen_q1']})")
            print(f"       Q2 Votes: {v2_str}  (Qwen={item['qwen_q2']})")
            print(f"       Qwen Extracted -> Male: {item['male_labels']} | Female: {item['female_labels']} | Tags: {item['thematic_tags']}")
            if item["notes"]:
                print(f"       Student Notes  -> {' ; '.join(item['notes'])}")
            print(f"       Text: \"{snippet}\"")

        if len(student_disagreements) > 8:
            print(f"\n     ... plus {len(student_disagreements) - 8} more student-vs-student disagreements.")

        print(f"\n  B. Unanimous Students vs. Qwen Disagreements: {len(qwen_disagreements)} of 90 posts")
        for item in qwen_disagreements[:6]:
            v1_str = ", ".join(f"{k}={v}" for k, v in item["v1"].items())
            v2_str = ", ".join(f"{k}={v}" for k, v in item["v2"].items())
            snippet = textwrap.shorten(item["target_text"], width=180, placeholder="...")

            print(f"\n     • Post [{item['doc_id']}] (Block {item['block']} | r/{item['subreddit']} {item['doc_type']})")
            print(f"       Q1: Students [{v1_str}] vs. Qwen={item['qwen_q1']}")
            print(f"       Q2: Students [{v2_str}] vs. Qwen={item['qwen_q2']}")
            print(f"       Qwen Extracted -> Male: {item['male_labels']} | Female: {item['female_labels']} | Tags: {item['thematic_tags']}")
            if item["notes"]:
                print(f"       Student Notes  -> {' ; '.join(item['notes'])}")
            print(f"       Text: \"{snippet}\"")

        if len(qwen_disagreements) > 6:
            print(f"\n     ... plus {len(qwen_disagreements) - 6} more Student-vs-Qwen disagreements.")


if __name__ == "__main__":
    main()