from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Beauty Standards — Qwen Results Review",
    page_icon="🔎",
    layout="wide",
)

DEFAULT_INPUT = "results/beauty_classification_test500.csv"
THEME_LABELS = {
    "body_image_weight": "Body image / weight",
    "facial_beauty_ideals": "Facial beauty ideals",
    "cosmetic_surgery": "Cosmetic surgery",
    "makeup_styling_transformation": "Makeup / styling / transformation",
    "lookism_pretty_privilege": "Lookism / pretty privilege",
    "appearance_bullying": "Appearance bullying",
}
STANCE_ORDER = [
    "critical", "supportive", "accepting_normalizing", "questioning",
    "mixed", "neutral_descriptive", "unclear", "not_applicable",
]
SUBJECT_ORDER = [
    "fictional_character", "actor_actress", "both",
    "general_beauty_ideals", "unclear",
]
REVIEW_OPTIONS = ["Unreviewed", "Correct", "Incorrect", "Needs discussion"]


def parse_list(value: Any) -> list[str]:
    """Parse JSON lists, Python list strings, or comma-separated labels."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "null", "[]"}:
        return []
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(s)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
            if isinstance(parsed, str):
                return [parsed] if parsed.strip() else []
        except Exception:
            pass
    # qwen_beauty_themes is sometimes stored as comma-separated text.
    return [part.strip().strip("'\"") for part in s.split(",") if part.strip()]


def truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


@st.cache_data(show_spinner="Reading classification results...")
def load_data(file_bytes: bytes | None, path: str) -> pd.DataFrame:
    if file_bytes is not None:
        from io import BytesIO
        df = pd.read_csv(BytesIO(file_bytes))
    else:
        df = pd.read_csv(path)

    df.columns = [str(c).lstrip("\\").strip() for c in df.columns]
    for col in ["qwen_beauty_themes", "qwen_drama_mentions"]:
        if col in df.columns:
            df[col + "_list"] = df[col].apply(parse_list)

    if "qwen_beauty_relevant" in df.columns:
        df["qwen_beauty_relevant_bool"] = df["qwen_beauty_relevant"].apply(truthy)
    else:
        df["qwen_beauty_relevant_bool"] = False

    if "qwen_actor_appearance_discussion" in df.columns:
        df["qwen_actor_appearance_bool"] = df["qwen_actor_appearance_discussion"].apply(truthy)
    else:
        df["qwen_actor_appearance_bool"] = False

    if "qwen_casting_appearance_criticism" in df.columns:
        df["qwen_casting_criticism_bool"] = df["qwen_casting_appearance_criticism"].apply(truthy)
    else:
        df["qwen_casting_criticism_bool"] = False

    if "qwen_comparison_discussion" in df.columns:
        df["qwen_comparison_bool"] = df["qwen_comparison_discussion"].apply(truthy)
    else:
        df["qwen_comparison_bool"] = False

    if "created_utc" in df.columns:
        df["created_datetime"] = pd.to_datetime(df["created_utc"], unit="s", errors="coerce", utc=True)

    if "qwen_beauty_relevant_bool" in df.columns:
        df["review_status"] = "Unreviewed"

    return df


def label(value: Any) -> str:
    return str(value).replace("_", " ").strip().title()


st.title("Beauty Standards — Qwen Classification Review")
st.caption("Explore the Stage 2 pilot, inspect individual Reddit records, and export manual-review decisions.")

with st.sidebar:
    st.header("Load results")
    uploaded = st.file_uploader("Upload a classification CSV", type=["csv"])
    input_path = st.text_input("Or use a CSV path", value=DEFAULT_INPUT)
    st.caption("When running on the cluster, the default path is relative to your team6 directory.")

try:
    raw_bytes = uploaded.getvalue() if uploaded is not None else None
    df = load_data(raw_bytes, input_path)
except Exception as exc:
    st.error(f"Could not load the CSV: {exc}")
    st.info("Check the path and make sure the file is a readable CSV.")
    st.stop()

required = ["qwen_beauty_relevant"]
missing = [c for c in required if c not in df.columns]
if missing:
    st.error(f"Missing expected Stage 2 column(s): {missing}")
    st.stop()

total = len(df)
relevant = int(df["qwen_beauty_relevant_bool"].sum())
irrelevant = total - relevant
parse_errors = int(df.get("qwen_parse_error", pd.Series([False] * total)).apply(truthy).sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Records in file", f"{total:,}")
k2.metric("Beauty-relevant", f"{relevant:,}", f"{relevant / total:.1%}" if total else "—")
k3.metric("Not relevant", f"{irrelevant:,}", f"{irrelevant / total:.1%}" if total else "—")
k4.metric("Qwen parse errors", f"{parse_errors:,}")

tab_overview, tab_themes, tab_patterns, tab_review = st.tabs(
    ["Overview", "Beauty themes", "Audience & drama patterns", "Record browser / review"]
)

with tab_overview:
    st.subheader("Relevance split")
    overview = pd.DataFrame({
        "Classification": ["Beauty-relevant", "Not beauty-relevant"],
        "Records": [relevant, irrelevant],
    })
    c1, c2 = st.columns([1, 1])
    with c1:
        fig = px.pie(overview, names="Classification", values="Records", hole=0.55)
        fig.update_layout(margin=dict(t=20, b=20, l=10, r=10), legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("**Data-quality checks**")
        st.write(f"- Rows with missing target text: {int(df.get('target_text', pd.Series(dtype=str)).fillna('').astype(str).str.strip().eq('').sum()):,}")
        st.write(f"- Qwen parse errors: {parse_errors:,}")
        st.write(f"- Unique threads: {df['thread_id'].nunique():,}" if "thread_id" in df else "- Thread IDs unavailable")
        st.write(f"- Subreddits: {df['subreddit'].nunique():,}" if "subreddit" in df else "- Subreddit field unavailable")
        if "created_datetime" in df and df["created_datetime"].notna().any():
            st.write(f"- Date range: {df['created_datetime'].min().date()} to {df['created_datetime'].max().date()}")
    st.warning(
        "Interpretation note: this is a 500-record pilot drawn from the 59,040 first-stage beauty candidates, "
        "not a random sample of the entire Reddit corpus. Stage 2 relevance rates should not be generalized "
        "to all Reddit records without accounting for the first-stage filtering."
    )

with tab_themes:
    st.subheader("Frequency of beauty themes")
    rel_df = df[df["qwen_beauty_relevant_bool"]].copy()
    theme_rows = []
    for _, row in rel_df.iterrows():
        for theme in row.get("qwen_beauty_themes_list", []):
            theme_rows.append({"Theme": THEME_LABELS.get(theme, label(theme)), "theme_code": theme})
    if theme_rows:
        theme_counts = pd.DataFrame(theme_rows).groupby(["Theme", "theme_code"]).size().reset_index(name="Records")
        theme_counts = theme_counts.sort_values("Records", ascending=True)
        fig = px.bar(theme_counts, x="Records", y="Theme", orientation="h", text="Records")
        fig.update_layout(yaxis_title="", xaxis_title="Number of records", margin=dict(l=10, r=20, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Themes are multi-label: one record may contribute to more than one bar.")
        combo_counts = (
            rel_df["qwen_beauty_themes_list"]
            .apply(lambda x: " + ".join(sorted(x)) if x else "(no theme assigned)")
            .value_counts().head(15).rename_axis("Theme combination").reset_index(name="Records")
        )
        st.markdown("**Most common theme combinations**")
        st.dataframe(combo_counts, use_container_width=True, hide_index=True)
    else:
        st.info("No beauty-relevant records with parsed themes were found.")

with tab_patterns:
    st.subheader("Audience stance")
    rel_df = df[df["qwen_beauty_relevant_bool"]].copy()
    c1, c2 = st.columns(2)
    with c1:
        if "qwen_audience_stance" in rel_df:
            stance = rel_df["qwen_audience_stance"].fillna("missing").map(label).value_counts().rename_axis("Stance").reset_index(name="Records")
            fig = px.bar(stance.sort_values("Records"), x="Records", y="Stance", orientation="h", text="Records")
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        if "qwen_appearance_subject" in rel_df:
            subject = rel_df["qwen_appearance_subject"].fillna("missing").map(label).value_counts().rename_axis("Subject").reset_index(name="Records")
            fig = px.bar(subject.sort_values("Records"), x="Records", y="Subject", orientation="h", text="Records")
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Drama mentions**")
    drama_rows = []
    for _, row in rel_df.iterrows():
        for drama in row.get("qwen_drama_mentions_list", []):
            drama_rows.append({"Drama": drama})
    if drama_rows:
        dramas = pd.DataFrame(drama_rows)["Drama"].value_counts().rename_axis("Drama").reset_index(name="Records")
        fig = px.bar(dramas.sort_values("Records"), x="Records", y="Drama", orientation="h", text="Records")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No explicit drama mentions were extracted in the relevant records.")

    bool_metrics = {
        "Actor appearance discussion": "qwen_actor_appearance_bool",
        "Casting appearance criticism": "qwen_casting_criticism_bool",
        "Cross-drama comparison": "qwen_comparison_bool",
    }
    metric_data = [{"Dimension": name, "Records": int(rel_df[col].sum())} for name, col in bool_metrics.items() if col in rel_df]
    if metric_data:
        st.markdown("**Additional discussion dimensions**")
        st.dataframe(pd.DataFrame(metric_data), use_container_width=True, hide_index=True)

with tab_review:
    st.subheader("Search, filter, and manually inspect records")
    with st.expander("Filters", expanded=True):
        a, b, c = st.columns(3)
        relevant_choice = a.selectbox("Relevance", ["All", "Beauty-relevant", "Not beauty-relevant"])
        theme_values = sorted({t for items in df.get("qwen_beauty_themes_list", pd.Series([[]] * total)) for t in items})
        theme_choice = b.multiselect("Theme", theme_values, format_func=lambda x: THEME_LABELS.get(x, label(x)))
        stance_values = sorted(df["qwen_audience_stance"].dropna().astype(str).unique()) if "qwen_audience_stance" in df else []
        stance_choice = c.multiselect("Audience stance", stance_values, format_func=label)
        d, e = st.columns(2)
        drama_values = sorted({x for items in df.get("qwen_drama_mentions_list", pd.Series([[]] * total)) for x in items})
        drama_choice = d.multiselect("Drama mentioned", drama_values)
        subject_values = sorted(df["qwen_appearance_subject"].dropna().astype(str).unique()) if "qwen_appearance_subject" in df else []
        subject_choice = e.multiselect("Appearance subject", subject_values, format_func=label)
        search_text = st.text_input("Search target text, evidence, or reasoning")
    filtered = df.copy()
    if relevant_choice == "Beauty-relevant":
        filtered = filtered[filtered["qwen_beauty_relevant_bool"]]
    elif relevant_choice == "Not beauty-relevant":
        filtered = filtered[~filtered["qwen_beauty_relevant_bool"]]
    if theme_choice:
        filtered = filtered[filtered["qwen_beauty_themes_list"].apply(lambda xs: any(t in xs for t in theme_choice))]
    if stance_choice and "qwen_audience_stance" in filtered:
        filtered = filtered[filtered["qwen_audience_stance"].astype(str).isin(stance_choice)]
    if drama_choice:
        filtered = filtered[filtered["qwen_drama_mentions_list"].apply(lambda xs: any(d in xs for d in drama_choice))]
    if subject_choice and "qwen_appearance_subject" in filtered:
        filtered = filtered[filtered["qwen_appearance_subject"].astype(str).isin(subject_choice)]
    if search_text.strip():
        searchable = (
            filtered.get("target_text", "").fillna("").astype(str)
            + " " + filtered.get("qwen_evidence_quote", "").fillna("").astype(str)
            + " " + filtered.get("qwen_reasoning", "").fillna("").astype(str)
        )
        filtered = filtered[searchable.str.contains(search_text, case=False, regex=False)]

    st.write(f"Showing **{len(filtered):,}** of {total:,} records.")
    display_cols = [c for c in [
        "_stage2_row_id", "doc_id", "thread_id", "subreddit", "qwen_beauty_relevant",
        "qwen_beauty_themes", "qwen_appearance_subject", "qwen_audience_stance",
        "qwen_drama_mentions", "qwen_drama_scope", "qwen_parse_error"
    ] if c in filtered.columns]
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True, height=300)

    id_col = "_stage2_row_id" if "_stage2_row_id" in filtered.columns else "doc_id"
    if len(filtered):
        choices = filtered.index.tolist()
        selected_idx = st.selectbox(
            "Choose a record to inspect",
            choices,
            format_func=lambda i: f"Row {i} | {filtered.loc[i, 'doc_id'] if 'doc_id' in filtered else i} | "
                                 f"{'relevant' if filtered.loc[i, 'qwen_beauty_relevant_bool'] else 'not relevant'}",
        )
        row = df.loc[selected_idx]
        st.markdown("---")
        st.markdown("#### Original target text")
        st.write(row.get("target_text", ""))
        with st.expander("Context block (use only to resolve references)"):
            st.write(row.get("context_block", ""))
        st.markdown("#### Qwen classification")
        fields = [
            "qwen_beauty_relevant", "qwen_beauty_themes", "qwen_appearance_subject",
            "qwen_actor_appearance_discussion", "qwen_actor_attractiveness_evaluation",
            "qwen_casting_appearance_criticism", "qwen_character_styling_trope",
            "qwen_narrative_beauty_pressure", "qwen_audience_stance", "qwen_stance_target",
            "qwen_drama_mentions", "qwen_drama_scope", "qwen_comparison_discussion",
            "qwen_evidence_quote", "qwen_reasoning", "qwen_parse_error",
        ]
        for field in fields:
            if field in row.index:
                st.markdown(f"**{label(field.removeprefix('qwen_'))}:** {row[field]}")
        if "context_block" in row.index:
            st.caption("Review rule: decide relevance, themes, stance, and evidence from target text—not from context alone.")

        review_key = f"review_{row.get(id_col, selected_idx)}"
        current_review = st.session_state.get(review_key, "Unreviewed")
        new_review = st.selectbox("Manual review decision", REVIEW_OPTIONS, index=REVIEW_OPTIONS.index(current_review), key=review_key)
        note_key = f"note_{row.get(id_col, selected_idx)}"
        st.text_area("Reviewer note (optional)", key=note_key)
        review_record = {
            "stage2_row_id": row.get("_stage2_row_id", selected_idx),
            "doc_id": row.get("doc_id", ""),
            "thread_id": row.get("thread_id", ""),
            "review_status": new_review,
            "review_note": st.session_state.get(note_key, ""),
        }
        st.session_state.setdefault("review_records", {})
        st.session_state["review_records"][str(review_record["stage2_row_id"])] = review_record

    if st.session_state.get("review_records"):
        review_df = pd.DataFrame(list(st.session_state["review_records"].values()))
        st.download_button(
            "Download manual-review decisions (CSV)",
            data=review_df.to_csv(index=False).encode("utf-8"),
            file_name="beauty_stage2_manual_review.csv",
            mime="text/csv",
        )

st.sidebar.markdown("---")
st.sidebar.caption("This browser is for reviewing model outputs, not treating model labels as ground truth.")
