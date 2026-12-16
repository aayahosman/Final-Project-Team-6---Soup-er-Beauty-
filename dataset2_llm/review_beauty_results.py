## Kelly Chen
## Script for LLM classification with result output

from __future__ import annotations

import ast
import json
import re
from io import BytesIO
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Beauty Standards — Qwen Results Review",
    page_icon="🔎",
    layout="wide",
)

#DEFAULT_INPUT = "results/beauty_classification_test500.csv"
DEFAULT_INPUT = "results/beauty_classification_all.csv"

THEME_LABELS = {
    "body_image_weight": "Body image / weight",
    "facial_beauty_ideals": "Facial beauty ideals",
    "cosmetic_surgery": "Cosmetic surgery",
    "makeup_styling_transformation": "Makeup / styling / transformation",
    "lookism_pretty_privilege": "Lookism / pretty privilege",
    "appearance_bullying": "Appearance bullying",
}

TARGET_DRAMAS = [
    "Boys Over Flowers",
    "Birth of a Beauty",
    "My ID Is Gangnam Beauty",
    "True Beauty",
    "Mask Girl",
]

REVIEW_OPTIONS = [
    "Unreviewed",
    "Correct",
    "Incorrect",
    "Needs discussion",
]


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def parse_list(value: Any) -> list[str]:
    """Parse JSON lists, Python list strings, or comma-separated labels."""

    if value is None or (
        isinstance(value, float) and pd.isna(value)
    ):
        return []

    if isinstance(value, list):
        return [
            str(x).strip()
            for x in value
            if str(x).strip()
        ]

    s = str(value).strip()

    if not s or s.lower() in {
        "nan", "none", "null", "[]"
    }:
        return []

    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(s)

            if isinstance(parsed, list):
                return [
                    str(x).strip()
                    for x in parsed
                    if str(x).strip()
                ]

            if isinstance(parsed, str):
                return [parsed] if parsed.strip() else []

        except Exception:
            pass

    # Fallback for comma-separated labels
    return [
        part.strip().strip("'\"")
        for part in s.split(",")
        if part.strip()
    ]


def truthy(value: Any) -> bool:
    """Convert common CSV boolean representations to bool."""

    if isinstance(value, bool):
        return value

    if value is None or (
        isinstance(value, float) and pd.isna(value)
    ):
        return False

    return str(value).strip().lower() in {
        "1", "true", "yes", "y"
    }


def label(value: Any) -> str:
    """Convert snake_case labels into readable text."""

    return str(value).replace("_", " ").strip().title()


def normalize_drama_name(value: Any) -> str:
    """Normalize drama names for flexible matching."""

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def match_target_drama(value: Any) -> str | None:
    """
    Match a Qwen drama mention to one of the five selected dramas.

    Handles variations such as:
    - Boys Over Flowers
    - boys_over_flowers
    - Boys Over Flowers (2009)
    """

    normalized = normalize_drama_name(value)

    if not normalized:
        return None

    for target in TARGET_DRAMAS:
        target_normalized = normalize_drama_name(target)

        if (
            target_normalized in normalized
            or normalized in target_normalized
        ):
            return target

    return None



def classify_stance_target(value: Any) -> str:
    """Map Qwen stance target labels into interpretable categories."""

    targets = parse_list(value)

    if not targets:
        return "Unclear / not applicable"

    target = targets[0].strip().lower()

    target_mapping = {
        "real_actor_or_actress": "Actor / actress",
        "fictional_character": "Fictional character",
        "societal_beauty_norms": "Societal beauty norms",
        "drama_portrayal": "Drama portrayal",
        "cosmetic_procedures": "Cosmetic procedures",
        "korean_entertainment_industry": "Korean entertainment industry",
        "multiple_targets": "Multiple targets",
        "unclear": "Unclear / not applicable",
        "not_applicable": "Unclear / not applicable",
    }

    return target_mapping.get(
        target,
        "Uncategorized"
    )

# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------


@st.cache_data(show_spinner="Reading classification results...")
def load_data(
    file_bytes: bytes | None,
    path: str
) -> pd.DataFrame:

    if file_bytes is not None:
        df = pd.read_csv(BytesIO(file_bytes))
    else:
        df = pd.read_csv(path)

    # Clean column names
    df.columns = [
        str(c).lstrip("\\").strip()
        for c in df.columns
    ]

    # Parse list columns
    for col in [
        "qwen_beauty_themes",
        "qwen_drama_mentions",
        "qwen_stance_target",
    ]:
        if col in df.columns:
            df[col + "_list"] = df[col].apply(parse_list)
        else:
            df[col + "_list"] = [[] for _ in range(len(df))]

    # Relevance
    if "qwen_beauty_relevant" in df.columns:
        df["qwen_beauty_relevant_bool"] = (
            df["qwen_beauty_relevant"].apply(truthy)
        )
    else:
        df["qwen_beauty_relevant_bool"] = False

    # Additional boolean fields
    boolean_columns = {
        "qwen_actor_appearance_discussion":
            "qwen_actor_appearance_bool",

        "qwen_casting_appearance_criticism":
            "qwen_casting_criticism_bool",

        "qwen_comparison_discussion":
            "qwen_comparison_bool",
    }

    for source_col, new_col in boolean_columns.items():
        if source_col in df.columns:
            df[new_col] = df[source_col].apply(truthy)
        else:
            df[new_col] = False

    # Convert Unix timestamps
    if "created_utc" in df.columns:
        df["created_datetime"] = pd.to_datetime(
            df["created_utc"],
            unit="s",
            errors="coerce",
            utc=True,
        )

    return df


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------

st.title("Beauty Standards — Qwen Classification Review")

st.caption(
    "Explore the Stage 2 pilot, inspect individual Reddit "
    "records, and export manual-review decisions."
)

with st.sidebar:
    st.header("Load results")

    uploaded = st.file_uploader(
        "Upload a classification CSV",
        type=["csv"],
    )

    input_path = st.text_input(
        "Or use a CSV path",
        value=DEFAULT_INPUT,
    )

    st.caption(
        "When running on the cluster, the default path "
        "is relative to your team6 directory."
    )


# ---------------------------------------------------------
# LOAD AND VALIDATE
# ---------------------------------------------------------

try:
    raw_bytes = (
        uploaded.getvalue()
        if uploaded is not None
        else None
    )

    df = load_data(raw_bytes, input_path)

except Exception as exc:
    st.error(f"Could not load the CSV: {exc}")
    st.info(
        "Check the path and make sure the file is a readable CSV."
    )
    st.stop()


required = ["qwen_beauty_relevant"]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    st.error(
        f"Missing expected Stage 2 column(s): {missing}"
    )
    st.stop()


# ---------------------------------------------------------
# SUMMARY METRICS
# ---------------------------------------------------------

total = len(df)

relevant = int(
    df["qwen_beauty_relevant_bool"].sum()
)

irrelevant = total - relevant

parse_error_series = df.get(
    "qwen_parse_error",
    pd.Series([False] * total, index=df.index),
)

parse_errors = int(
    parse_error_series.apply(truthy).sum()
)

k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "Records in file",
    f"{total:,}"
)

k2.metric(
    "Beauty-relevant",
    f"{relevant:,}",
    f"{relevant / total:.1%}" if total else "—",
)

k3.metric(
    "Not relevant",
    f"{irrelevant:,}",
    f"{irrelevant / total:.1%}" if total else "—",
)

k4.metric(
    "Qwen parse errors",
    f"{parse_errors:,}"
)


# ---------------------------------------------------------
# TABS
# ---------------------------------------------------------

tab_overview, tab_themes, tab_patterns, tab_review, tab_era = st.tabs(
    [
        "Overview",
        "Beauty themes",
        "Audience & drama patterns",
        "Record browser / review",
        "Era & RQ3 Trends",
    ]
)


# =========================================================
# TAB 1: OVERVIEW
# =========================================================

with tab_overview:

    st.subheader("Relevance split")

    overview = pd.DataFrame({
        "Classification": [
            "Beauty-relevant",
            "Not beauty-relevant",
        ],
        "Records": [
            relevant,
            irrelevant,
        ],
    })

    c1, c2 = st.columns([1, 1])

    with c1:

        fig = px.pie(
            overview,
            names="Classification",
            values="Records",
            hole=0.55,
        )

        fig.update_layout(
            margin=dict(
                t=20, b=20, l=10, r=10
            ),
            legend_title_text="",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="overview_relevance_pie",
        )

    with c2:

        st.markdown("**Data-quality checks**")

        missing_text = 0

        if "target_text" in df.columns:
            missing_text = int(
                df["target_text"]
                .fillna("")
                .astype(str)
                .str.strip()
                .eq("")
                .sum()
            )

        st.write(
            f"- Rows with missing target text: {missing_text:,}"
        )

        st.write(
            f"- Qwen parse errors: {parse_errors:,}"
        )

        if "thread_id" in df.columns:
            st.write(
                f"- Unique threads: {df['thread_id'].nunique():,}"
            )
        else:
            st.write("- Thread IDs unavailable")

        if "subreddit" in df.columns:
            st.write(
                f"- Subreddits: {df['subreddit'].nunique():,}"
            )
        else:
            st.write("- Subreddit field unavailable")

        if (
            "created_datetime" in df.columns
            and df["created_datetime"].notna().any()
        ):
            st.write(
                f"- Date range: "
                f"{df['created_datetime'].min().date()} "
                f"to "
                f"{df['created_datetime'].max().date()}"
            )


# =========================================================
# TAB 2: BEAUTY THEMES
# =========================================================

with tab_themes:

    rel_df = df[
        df["qwen_beauty_relevant_bool"]
    ].copy()

    # -----------------------------------------------------
    # OVERALL BEAUTY THEME FREQUENCIES
    # -----------------------------------------------------

    st.subheader("Frequency of beauty themes")

    theme_rows = []

    for _, row in rel_df.iterrows():

        themes = row.get(
            "qwen_beauty_themes_list",
            []
        )

        for theme in themes:

            theme_rows.append({
                "Theme": THEME_LABELS.get(
                    theme,
                    label(theme)
                ),
                "theme_code": theme,
            })

    if theme_rows:

        theme_counts = (
            pd.DataFrame(theme_rows)
            .groupby(["Theme", "theme_code"])
            .size()
            .reset_index(name="Records")
            .sort_values("Records", ascending=True)
        )

        fig = px.bar(
            theme_counts,
            x="Records",
            y="Theme",
            orientation="h",
            text="Records",
        )

        fig.update_layout(
            yaxis_title="",
            xaxis_title="Number of records",
            margin=dict(
                l=10, r=20, t=20, b=20
            ),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="overall_beauty_themes",
        )

        st.caption(
            "Themes are multi-label: one record may contribute "
            "to more than one bar."
        )

        # Most common combinations
        combo_counts = (
            rel_df["qwen_beauty_themes_list"]
            .apply(
                lambda x: " + ".join(sorted(x))
                if x else "(no theme assigned)"
            )
            .value_counts()
            .head(15)
            .rename_axis("Theme combination")
            .reset_index(name="Records")
        )

        st.markdown("**Most common theme combinations**")

        st.dataframe(
            combo_counts,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No beauty-relevant records with parsed themes were found."
        )


    # -----------------------------------------------------
    # BEAUTY THEMES ACROSS FIVE SELECTED DRAMAS
    # -----------------------------------------------------

    st.markdown("---")

    st.subheader(
        "Beauty themes across the five selected dramas"
    )

    st.caption(
        "Compare the frequency of different beauty themes "
        "in discussions explicitly attributed to each selected drama."
    )

    drama_theme_rows = []

    for _, row in rel_df.iterrows():

        themes = row.get(
            "qwen_beauty_themes_list",
            []
        )

        dramas = row.get(
            "qwen_drama_mentions_list",
            []
        )

        matched_dramas = set()

        for drama in dramas:

            matched_drama = match_target_drama(drama)

            if matched_drama:
                matched_dramas.add(matched_drama)

        for drama in matched_dramas:

            for theme in themes:

                drama_theme_rows.append({
                    "Drama": drama,
                    "Theme": THEME_LABELS.get(
                        theme,
                        label(theme)
                    ),
                })

    if drama_theme_rows:

        drama_theme_counts = (
            pd.DataFrame(drama_theme_rows)
            .groupby(["Drama", "Theme"])
            .size()
            .reset_index(name="Records")
        )

        # Preserve the same drama order in the chart
        drama_theme_counts["Drama"] = pd.Categorical(
            drama_theme_counts["Drama"],
            categories=TARGET_DRAMAS,
            ordered=True,
        )

        drama_theme_counts = drama_theme_counts.sort_values(
            ["Drama", "Theme"]
        )

        fig = px.bar(
            drama_theme_counts,
            x="Drama",
            y="Records",
            color="Theme",
            barmode="group",
            category_orders={
                "Drama": TARGET_DRAMAS,
            },
            title="Beauty theme frequency by drama",
        )

        fig.update_layout(
            xaxis_title="K-Drama",
            yaxis_title="Number of records",
            legend_title="Theme",
            margin=dict(
                l=10, r=20, t=50, b=20
            ),
            xaxis_tickangle=-25,
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="beauty_themes_by_drama",
        )

        st.caption(
            "Counts include beauty-relevant records explicitly "
            "attributed to each selected drama. A record may "
            "contribute to multiple themes or dramas. Records "
            "without an explicit match to one of the five dramas "
            "are excluded."
        )

        # Show the underlying counts
        st.markdown("**Theme counts by drama**")

        drama_pivot = (
            drama_theme_counts
            .pivot(
                index="Theme",
                columns="Drama",
                values="Records",
            )
            .reindex(columns=TARGET_DRAMAS)
            .fillna(0)
            .astype(int)
        )

        st.dataframe(
            drama_pivot,
            use_container_width=True,
        )

    else:

        st.info(
            "No beauty-relevant records were explicitly attributed "
            "to the five selected dramas. Check the values in "
            "qwen_drama_mentions."
        )


# =========================================================
# TAB 3: AUDIENCE AND DRAMA PATTERNS
# =========================================================

with tab_patterns:

    rel_df = df[
        df["qwen_beauty_relevant_bool"]
    ].copy()

    st.subheader("Audience stance")

    c1, c2 = st.columns(2)

    # Audience stance
    with c1:

        if "qwen_audience_stance" in rel_df.columns:

            stance = (
                rel_df["qwen_audience_stance"]
                .fillna("missing")
                .map(label)
                .value_counts()
                .rename_axis("Stance")
                .reset_index(name="Records")
            )

            fig = px.bar(
                stance.sort_values("Records"),
                x="Records",
                y="Stance",
                orientation="h",
                text="Records",
            )

            fig.update_layout(
                title="Audience stance",
                xaxis_title="Number of records",
                yaxis_title="",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="audience_stance_chart",
            )

        else:

            st.info("Audience stance column unavailable.")


    # Appearance subject
    with c2:

        if "qwen_appearance_subject" in rel_df.columns:

            subject = (
                rel_df["qwen_appearance_subject"]
                .fillna("missing")
                .map(label)
                .value_counts()
                .rename_axis("Subject")
                .reset_index(name="Records")
            )

            fig = px.bar(
                subject.sort_values("Records"),
                x="Records",
                y="Subject",
                orientation="h",
                text="Records",
            )

            fig.update_layout(
                title="Appearance subject",
                xaxis_title="Number of records",
                yaxis_title="",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="appearance_subject_chart",
            )

        else:

            st.info("Appearance subject column unavailable.")

    
    # -----------------------------------------------------
    # AUDIENCE STANCE BY SELECTED TARGET
    # -----------------------------------------------------

    st.markdown("---")
    st.subheader("Audience stance by target")

    target_mapping = {
        "real_actor_or_actress": "Actor / actress",
        "fictional_character": "Fictional character",
        "societal_beauty_norms": "Societal beauty norms",
        "drama_portrayal": "Drama portrayal",
        "cosmetic_procedures": "Cosmetic procedures",
        "korean_entertainment_industry": "Korean entertainment industry",
        "multiple_targets": "Multiple targets",
    }

    stance_target_df = rel_df.copy()

    stance_target_df["Stance target group"] = (
        stance_target_df["qwen_stance_target"]
        .apply(
            lambda x: target_mapping.get(
                parse_list(x)[0].lower(),
                "Unclear / not applicable"
            ) if parse_list(x) else "Unclear / not applicable"
        )
    )

    available_targets = [
        "Actor / actress",
        "Fictional character",
        "Societal beauty norms",
        "Drama portrayal",
        "Cosmetic procedures",
        "Korean entertainment industry",
        "Multiple targets",
    ]

    view_choice = st.selectbox(
        "Choose targets to compare",
        [
            "Actor vs. fictional character",
            "All targets",
            "Select individual targets",
        ],
    )

    if view_choice == "Actor vs. fictional character":
        selected_targets = [
            "Actor / actress",
            "Fictional character",
        ]

    elif view_choice == "All targets":
        selected_targets = available_targets

    else:
        selected_targets = st.multiselect(
            "Select stance targets",
            available_targets,
            default=["Actor / actress", "Fictional character"],
        )

    plot_df = stance_target_df[
        stance_target_df["Stance target group"].isin(selected_targets)
    ].copy()

    if not plot_df.empty:

        breakdown = (
            plot_df.groupby(
                ["Stance target group", "qwen_audience_stance"],
                observed=True,
            )
            .size()
            .reset_index(name="Records")
        )

        breakdown["Percentage"] = (
            breakdown["Records"]
            / breakdown.groupby(
                "Stance target group"
            )["Records"].transform("sum")
            * 100
        )

        breakdown["Audience stance"] = (
            breakdown["qwen_audience_stance"].map(label)
        )

        fig = px.bar(
            breakdown,
            x="Stance target group",
            y="Percentage",
            color="Audience stance",
            barmode="stack",
            text=breakdown["Percentage"].map(
                lambda x: f"{x:.1f}%" if x >= 4 else ""
            ),
            title="Audience stance distribution by target",
            labels={
                "Stance target group": "Target",
                "Percentage": "Percentage of records",
            },
        )

        fig.update_layout(
            yaxis_title="Percentage (%)",
            yaxis_range=[0, 100],
            yaxis_ticksuffix="%",
            xaxis_title="Stance target",
            legend_title="Audience stance",
        )

        fig.update_traces(
            textposition="inside",
            insidetextanchor="middle",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="audience_stance_by_target_chart",
        )

    else:
        st.info("No records found for the selected targets.")

    # -----------------------------------------------------
    # DRAMA MENTIONS: BEAUTY-RELEVANT RECORDS ONLY
    # -----------------------------------------------------

    st.markdown("---")
    st.subheader("Drama mentions in beauty-related discussions")

    st.caption(
        "Shows the most frequently mentioned dramas among "
        "beauty-relevant records. Each record contributes "
        "at most once per drama."
    )

    def get_drama_counts(data):

        drama_rows = []

        for _, row in data.iterrows():

            seen_drama_names = set()

            for drama in row.get(
                "qwen_drama_mentions_list",
                []
            ):

                drama_name = str(drama).strip()
                drama_key = normalize_drama_name(drama_name)

                if (
                    not drama_name
                    or not drama_key
                    or drama_key in seen_drama_names
                ):
                    continue

                seen_drama_names.add(drama_key)

                drama_rows.append({
                    "Drama_key": drama_key,
                    "Drama": drama_name,
                })

        if not drama_rows:
            return pd.DataFrame(
                columns=["Drama_key", "Drama", "Records"]
            )

        return (
            pd.DataFrame(drama_rows)
            .groupby(
                ["Drama_key", "Drama"],
                as_index=False
            )
            .size()
            .rename(columns={"size": "Records"})
            .sort_values("Records", ascending=False)
        )

    # Count mentions only among beauty-relevant records
    drama_counts = get_drama_counts(rel_df)

    if not drama_counts.empty:

        total_shows = drama_counts["Drama_key"].nunique()

        st.metric(
            "Distinct shows mentioned",
            total_shows
        )

        top_drama_counts = drama_counts.head(10)

        fig = px.bar(
            top_drama_counts,
            x="Drama",
            y="Records",
            text="Records",
            title="Top 10 Most Mentioned Dramas",
        )

        fig.update_traces(
            textposition="outside",
            cliponaxis=False,
        )

        fig.update_layout(
            xaxis_tickangle=-45,
            xaxis_title="Drama",
            yaxis_title="Number of beauty-relevant records",
            showlegend=False,
            margin=dict(l=10, r=20, t=50, b=80),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key="beauty_relevant_drama_mentions",
        )

        with st.expander("View all mentioned dramas"):
            st.dataframe(
                drama_counts[["Drama", "Records"]],
                use_container_width=True,
                hide_index=True,
            )

    else:
        st.info(
            "No drama mentions found in beauty-relevant records."
        )


# =========================================================
# TAB 4: RECORD BROWSER AND MANUAL REVIEW
# =========================================================

with tab_review:

    st.subheader(
        "Search, filter, and manually inspect records"
    )

    # -----------------------------------------------------
    # FILTERS
    # -----------------------------------------------------

    with st.expander("Filters", expanded=True):

        a, b, c = st.columns(3)

        relevant_choice = a.selectbox(
            "Relevance",
            [
                "All",
                "Beauty-relevant",
                "Not beauty-relevant",
            ],
        )

        theme_values = sorted({
            theme
            for items in df["qwen_beauty_themes_list"]
            for theme in items
        })

        theme_choice = b.multiselect(
            "Theme",
            theme_values,
            format_func=lambda x: THEME_LABELS.get(
                x,
                label(x)
            ),
        )

        stance_values = (
            sorted(
                df["qwen_audience_stance"]
                .dropna()
                .astype(str)
                .unique()
            )
            if "qwen_audience_stance" in df.columns
            else []
        )

        stance_choice = c.multiselect(
            "Audience stance",
            stance_values,
            format_func=label,
        )

        d, e = st.columns(2)

        drama_values = sorted({
            drama
            for items in df["qwen_drama_mentions_list"]
            for drama in items
        })

        drama_choice = d.multiselect(
            "Drama mentioned",
            drama_values,
        )

        subject_values = (
            sorted(
                df["qwen_appearance_subject"]
                .dropna()
                .astype(str)
                .unique()
            )
            if "qwen_appearance_subject" in df.columns
            else []
        )

        subject_choice = e.multiselect(
            "Appearance subject",
            subject_values,
            format_func=label,
        )

        search_text = st.text_input(
            "Search target text, evidence, or reasoning"
        )


    # -----------------------------------------------------
    # APPLY FILTERS
    # -----------------------------------------------------

    filtered = df.copy()

    if relevant_choice == "Beauty-relevant":

        filtered = filtered[
            filtered["qwen_beauty_relevant_bool"]
        ]

    elif relevant_choice == "Not beauty-relevant":

        filtered = filtered[
            ~filtered["qwen_beauty_relevant_bool"]
        ]

    if theme_choice:

        filtered = filtered[
            filtered["qwen_beauty_themes_list"].apply(
                lambda xs: any(
                    theme in xs
                    for theme in theme_choice
                )
            )
        ]

    if (
        stance_choice
        and "qwen_audience_stance" in filtered.columns
    ):

        filtered = filtered[
            filtered["qwen_audience_stance"]
            .astype(str)
            .isin(stance_choice)
        ]

    if drama_choice:

        filtered = filtered[
            filtered["qwen_drama_mentions_list"].apply(
                lambda xs: any(
                    drama in xs
                    for drama in drama_choice
                )
            )
        ]

    if (
        subject_choice
        and "qwen_appearance_subject" in filtered.columns
    ):

        filtered = filtered[
            filtered["qwen_appearance_subject"]
            .astype(str)
            .isin(subject_choice)
        ]

    if search_text.strip():

        target_text = (
            filtered["target_text"]
            .fillna("")
            .astype(str)
            if "target_text" in filtered.columns
            else pd.Series("", index=filtered.index)
        )

        evidence_text = (
            filtered["qwen_evidence_quote"]
            .fillna("")
            .astype(str)
            if "qwen_evidence_quote" in filtered.columns
            else pd.Series("", index=filtered.index)
        )

        reasoning_text = (
            filtered["qwen_reasoning"]
            .fillna("")
            .astype(str)
            if "qwen_reasoning" in filtered.columns
            else pd.Series("", index=filtered.index)
        )

        searchable = (
            target_text
            + " "
            + evidence_text
            + " "
            + reasoning_text
        )

        filtered = filtered[
            searchable.str.contains(
                search_text,
                case=False,
                regex=False,
            )
        ]


    # -----------------------------------------------------
    # DISPLAY FILTERED RECORDS
    # -----------------------------------------------------

    st.write(
        f"Showing **{len(filtered):,}** of {total:,} records."
    )

    display_cols = [
        col
        for col in [
            "_stage2_row_id",
            "doc_id",
            "thread_id",
            "subreddit",
            "qwen_beauty_relevant",
            "qwen_beauty_themes",
            "qwen_appearance_subject",
            "qwen_audience_stance",
            "qwen_drama_mentions",
            "qwen_drama_scope",
            "qwen_parse_error",
        ]
        if col in filtered.columns
    ]

    if len(filtered):

        st.dataframe(
            filtered[display_cols],
            use_container_width=True,
            hide_index=True,
            height=300,
        )

    else:

        st.info(
            "No records match the selected filters."
        )


    # -----------------------------------------------------
    # INDIVIDUAL RECORD INSPECTION
    # -----------------------------------------------------

    if len(filtered):

        id_col = (
            "_stage2_row_id"
            if "_stage2_row_id" in filtered.columns
            else "doc_id"
        )

        choices = filtered.index.tolist()

        selected_idx = st.selectbox(
            "Choose a record to inspect",
            choices,
            format_func=lambda i: (
                f"Row {i} | "
                f"{filtered.loc[i, 'doc_id'] if 'doc_id' in filtered.columns else i} | "
                f"{'relevant' if filtered.loc[i, 'qwen_beauty_relevant_bool'] else 'not relevant'}"
            ),
        )

        row = df.loc[selected_idx]

        st.markdown("---")

        st.markdown("#### Original target text")

        st.write(
            row.get("target_text", "")
        )

        with st.expander(
            "Context block (use only to resolve references)"
        ):

            st.write(
                row.get("context_block", "")
            )

        st.markdown("#### Qwen classification")

        fields = [
            "qwen_beauty_relevant",
            "qwen_beauty_themes",
            "qwen_appearance_subject",
            "qwen_actor_appearance_discussion",
            "qwen_actor_attractiveness_evaluation",
            "qwen_casting_appearance_criticism",
            "qwen_character_styling_trope",
            "qwen_narrative_beauty_pressure",
            "qwen_audience_stance",
            "qwen_stance_target",
            "qwen_drama_mentions",
            "qwen_drama_scope",
            "qwen_comparison_discussion",
            "qwen_evidence_quote",
            "qwen_reasoning",
            "qwen_parse_error",
        ]

        for field in fields:

            if field in row.index:

                st.markdown(
                    f"**{label(field.removeprefix('qwen_'))}:** "
                    f"{row[field]}"
                )

        if "context_block" in row.index:

            st.caption(
                "Review rule: decide relevance, themes, stance, "
                "and evidence from target text—not from context alone."
            )


        # -------------------------------------------------
        # MANUAL REVIEW DECISION
        # -------------------------------------------------

        review_id = row.get(
            id_col,
            selected_idx
        )

        review_key = f"review_{review_id}"

        current_review = st.session_state.get(
            review_key,
            "Unreviewed"
        )

        new_review = st.selectbox(
            "Manual review decision",
            REVIEW_OPTIONS,
            index=REVIEW_OPTIONS.index(current_review),
            key=review_key,
        )

        note_key = f"note_{review_id}"

        st.text_area(
            "Reviewer note (optional)",
            key=note_key,
        )

        review_record = {
            "stage2_row_id": row.get(
                "_stage2_row_id",
                selected_idx
            ),
            "doc_id": row.get("doc_id", ""),
            "thread_id": row.get("thread_id", ""),
            "review_status": new_review,
            "review_note": st.session_state.get(
                note_key,
                ""
            ),
        }

        st.session_state.setdefault(
            "review_records",
            {}
        )

        st.session_state["review_records"][
            str(review_record["stage2_row_id"])
        ] = review_record


    # -----------------------------------------------------
    # EXPORT MANUAL REVIEW DECISIONS
    # -----------------------------------------------------

    if st.session_state.get("review_records"):

        review_df = pd.DataFrame(
            list(
                st.session_state["review_records"].values()
            )
        )

        st.download_button(
            "Download manual-review decisions (CSV)",
            data=review_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="beauty_stage2_manual_review.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------
# SIDEBAR FOOTER
# ---------------------------------------------------------

st.sidebar.markdown("---")

st.sidebar.caption(
    "This browser is for reviewing model outputs, "
    "not treating model labels as ground truth."
)


# TAB 5: ERA & RQ3 TRENDS

with tab_era:
    st.subheader("Beauty discourse across K-drama eras (2009–2023)")
    edf = pd.read_csv("tw106_era_analysis/pure_qwen_output_4500.csv")
    edf["rel"] = edf["is_beauty_discourse"].astype(str).str.lower().isin(["true", "1", "yes"])
    blues = ["#0D3B66", "#1D63B8", "#4A90E2", "#7FB3D5", "#B8D8E8", "#D6EAF8"]

    r1 = edf.groupby("era")["rel"].agg(Total="count", Relevant="sum").reset_index()
    r1["Rate (%)"] = (r1["Relevant"] / r1["Total"] * 100).round(1)
    f1 = px.bar(r1, x="era", y="Rate (%)", text="Rate (%)", color="era", color_discrete_sequence=["#0D3B66", "#2E75B6", "#6BAED6"], title="Beauty discourse rate across eras (N=4,500)")
    f1.update_traces(texttemplate="%{text}%", textposition="outside")
    f1.update_layout(showlegend=False, xaxis_title="", yaxis_range=[0, 100])
    st.plotly_chart(f1, use_container_width=True)
    rel_df = edf[edf["rel"]].copy()
    st.markdown("---")
    f_rows = []
    for _, r in rel_df.dropna(subset=["primary_focus"]).iterrows():
        for item in str(r["primary_focus"]).split(","):
            clean_f = item.strip().replace("_", " ").title()
            if clean_f:
                f_rows.append({"Era": r["era"], "Primary Focus": clean_f})
    f2_df = pd.DataFrame(f_rows).groupby(["Era", "Primary Focus"]).size().reset_index(name="Count")
    f2 = px.bar(f2_df, x="Era", y="Count", color="Primary Focus", barmode="group", color_discrete_sequence=blues, title="Primary focus shift across eras")
    f2.update_layout(xaxis_title="")
    st.plotly_chart(f2, use_container_width=True)

    st.markdown("---")
    rel_df["Stance"] = rel_df["stance_toward_beauty_norms"].fillna("").astype(str).str.replace("_", " ").str.title()
    f3_df = rel_df[rel_df["Stance"] != ""].groupby(["era", "Stance"]).size().reset_index(name="Count")
    f3 = px.bar(f3_df, x="era", y="Count", color="Stance", barmode="group", color_discrete_sequence=blues, title="Stance toward beauty norms across eras")
    f3.update_layout(xaxis_title="")
    st.plotly_chart(f3, use_container_width=True)

    st.markdown("---")
    rel_df["surg"] = rel_df["mentions_cosmetic_surgery"].astype(str).str.lower().isin(["true", "1", "yes"])
    r4 = rel_df.groupby("era")["surg"].mean().mul(100).round(1).reset_index(name="Surgery Rate (%)")
    f4 = px.bar(r4, x="era", y="Surgery Rate (%)", text="Surgery Rate (%)", color="era", color_discrete_sequence=["#0D3B66", "#2E75B6", "#6BAED6"], title="Cosmetic surgery mention rate among beauty posts")
    f4.update_traces(texttemplate="%{text}%", textposition="outside")
    f4.update_layout(showlegend=False, xaxis_title="", yaxis_range=[0, max(30, r4["Surgery Rate (%)"].max() + 10)])
    st.plotly_chart(f4, use_container_width=True)

