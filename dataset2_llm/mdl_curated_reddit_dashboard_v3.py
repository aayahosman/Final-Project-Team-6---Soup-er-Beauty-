"""CS315 Team 6: MyDramaList reviews and curated Reddit discussions dashboard.

Run from /home/shared/cs315/team6:
  PYTHONDONTWRITEBYTECODE=1 ./conda_env/bin/python -m streamlit run mdl_curated_reddit_dashboard_v3.py

Exploratory, Qwen-assisted descriptive analysis of RQ1, RQ2, RQ3.
Includes team-dashboard-style theme combinations and manual-review inspection.
"""
from pathlib import Path
import ast
import json
import re

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
MDL_DIR = ROOT / "ao106_mdl"
REDDIT_DIR = ROOT / "ao106_rq2"
DRAMA_YEARS = {
    "Boys Over Flowers": 2009,
    "Birth of a Beauty": 2014,
    "My ID Is Gangnam Beauty": 2018,
    "True Beauty": 2020,
    "Mask Girl": 2023,
}
STANCES = ["critical", "mixed", "neutral", "accepting", "unclear"]
STANCE_COLORS = {
    "critical": "#245C85", "mixed": "#D29B42", "neutral": "#A6ADB4",
    "accepting": "#65A38B", "unclear": "#806B9C",
}
PLATFORM_COLORS = {"MyDramaList": "#245C85", "Curated Reddit": "#C47A82"}
THEME_NAMES = {
    "korean_beauty_standards": "Korean beauty standards",
    "lookism_pretty_privilege": "Lookism / pretty privilege",
    "cosmetic_surgery": "Cosmetic surgery",
    "appearance_bullying": "Appearance bullying",
    "bare_face_insecurity": "Bare-face insecurity",
    "makeup_as_armor": "Makeup as armor",
}

st.set_page_config(page_title="Beauty Standards in K-Dramas | Team 6", page_icon="🎭", layout="wide")
st.title("Beauty Standards in K-Dramas")
st.caption("CS 315 · MyDramaList Reviews & Curated Reddit Discussions · Team 6")
st.markdown("**Research questions:** RQ1 · Recurring beauty standards | RQ2 · Audience responses | RQ3 · Comparisons across K-dramas released over the last decade")


def read_csv(path, **kwargs):
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path, low_memory=False, **kwargs)


def is_relevant(series):
    vals = series.astype("string").str.strip().str.lower()
    return vals.isin(["1", "1.0", "true", "yes", "y"])


def themes_list(val):
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if val is None or (not isinstance(val, (dict, list)) and pd.isna(val)):
        return []
    if isinstance(val, dict):
        return [str(k) for k, v in val.items() if v]
    val = str(val).strip()
    if not val or val.lower() in ["nan", "none", "[]", "{}"]:
        return []
    if val.startswith("[") or val.startswith("{"):
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(val)
                if isinstance(parsed, list):
                    return [str(t).strip() for t in parsed if str(t).strip()]
                if isinstance(parsed, dict):
                    return [str(k) for k, v in parsed.items() if v]
            except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
                pass
    return [t.strip().strip('"\'') for t in re.split(r"[,;|]", val) if t.strip()]


def label_theme(value):
    return THEME_NAMES.get(str(value), str(value).replace("_", " ").capitalize())


@st.cache_data(show_spinner="Loading MyDramaList reviews…")
def load_mdl():
    rel = pd.concat([
        read_csv(MDL_DIR / "mdl_qwen_relevance_results.csv", dtype={"review_id": str}),
        read_csv(MDL_DIR / "mdl_new_852_relevance_results.csv", dtype={"review_id": str}),
    ], ignore_index=True)
    stance = read_csv(MDL_DIR / "mdl_all_363_stance_final.csv", dtype={"review_id": str})
    rel["review_id"] = rel["review_id"].astype(str)
    stance["review_id"] = stance["review_id"].astype(str)
    if rel["review_id"].duplicated().any() or stance["review_id"].duplicated().any():
        raise ValueError("Duplicate MyDramaList review IDs: check source files.")
    if "audience_stance" in rel:
        rel = rel.drop(columns=["audience_stance", "stance_explanation", "stance_source"], errors="ignore")
    cols = [c for c in ["review_id", "audience_stance", "stance_explanation", "stance_source"] if c in stance]
    rel = rel.merge(stance[cols], on="review_id", how="left", validate="one_to_one")
    rel["relevant"] = is_relevant(rel["qwen_relevant"])
    rel["stance"] = rel["audience_stance"].fillna("not classified").astype(str).str.strip().str.lower()
    rel["drama"] = rel["drama_title"].fillna("Unknown").astype(str)
    rel["release_year"] = pd.to_numeric(rel.get("release_year", rel["drama"].map(DRAMA_YEARS)), errors="coerce")
    rel["text_display"] = rel["review_text"].fillna("").astype(str) if "review_text" in rel else rel.get("selftext", pd.Series("", index=rel.index)).fillna("").astype(str)
    rel["themes"] = rel["qwen_themes"].map(themes_list) if "qwen_themes" in rel else [[] for _ in range(len(rel))]
    rel["platform"] = "MyDramaList"
    return rel


@st.cache_data(show_spinner="Loading curated Reddit discussions…")
def load_reddit():
    rel = read_csv(REDDIT_DIR / "rq2_qwen_results_387.csv")
    stance = read_csv(REDDIT_DIR / "rq2_stance_results_129.csv")
    rel["relevant"] = is_relevant(rel["qwen_relevant"])
    relevant_idx = rel.index[rel["relevant"]]
    if len(relevant_idx) != len(stance):
        raise ValueError(f"Reddit: {len(relevant_idx)} relevant records but {len(stance)} stance labels.")
    # The stance CSV was generated by filtering the relevance CSV, preserving row order.
    # Check all shared identity/text columns to avoid silently attaching labels incorrectly.
    checked = False
    for field in ["doc_id", "comment_id", "text", "drama", "thread_title"]:
        if field in rel and field in stance:
            left = rel.loc[relevant_idx, field].fillna("").astype(str).reset_index(drop=True)
            right = stance[field].fillna("").astype(str).reset_index(drop=True)
            if not left.equals(right):
                raise ValueError(f"Reddit stance alignment mismatch in '{field}'.")
            checked = True
    if not checked:
        raise ValueError("Reddit stance CSV has no common column to verify row alignment.")
    rel["stance"] = "not classified"
    rel.loc[relevant_idx, "stance"] = stance["audience_stance"].fillna("unclear").astype(str).str.lower().to_numpy()
    if "stance_explanation" in stance:
        rel["stance_explanation"] = ""
        rel.loc[relevant_idx, "stance_explanation"] = stance["stance_explanation"].fillna("").astype(str).to_numpy()
    rel["drama"] = rel["drama"].fillna("Unknown").astype(str)
    rel["release_year"] = rel["drama"].map(DRAMA_YEARS)
    rel["text_display"] = rel["text"].fillna("").astype(str) if "text" in rel else rel.get("selftext", pd.Series("", index=rel.index)).fillna("").astype(str)
    rel["themes"] = rel["qwen_themes"].map(themes_list) if "qwen_themes" in rel else [[] for _ in range(len(rel))]
    rel["platform"] = "Curated Reddit"
    return rel


def theme_counts(data):
    relevant = data[data["relevant"]]
    exploded = relevant["themes"].explode().dropna()
    exploded = exploded[exploded.astype(str).str.strip().ne("")]
    return exploded.map(label_theme).value_counts()


def theme_rates_by_drama(data):
    relevant = data[data["relevant"] & data["themes"].map(bool)]
    if relevant.empty:
        return pd.DataFrame(columns=["Drama", "Theme", "Percent", "Count", "Denominator"])
    totals = relevant.groupby("drama").size()
    ex = relevant[["drama", "themes"]].explode("themes").dropna(subset=["themes"])
    ex = ex[ex["themes"].astype(str).str.strip().ne("")].copy()
    if ex.empty:
        return pd.DataFrame(columns=["Drama", "Theme", "Percent", "Count", "Denominator"])
    ex["Theme"] = ex["themes"].map(label_theme)
    counts = ex.groupby(["drama", "Theme"]).size().rename("Count").reset_index()
    counts["Denominator"] = counts["drama"].map(totals)
    counts["Percent"] = counts["Count"] / counts["Denominator"] * 100
    return counts.rename(columns={"drama": "Drama"})


def stance_counts(data):
    valid = data[data["relevant"] & data["stance"].isin(STANCES)]
    return valid["stance"].value_counts().reindex(STANCES, fill_value=0)


def stance_rates_by_drama(data):
    valid = data[data["relevant"] & data["stance"].isin(STANCES)]
    if valid.empty:
        return pd.DataFrame(columns=["Drama", "Stance", "Percent", "Count", "Denominator"])
    counts = valid.groupby(["drama", "stance"]).size().rename("Count").reset_index()
    denom = valid.groupby("drama").size()
    counts["Denominator"] = counts["drama"].map(denom)
    counts["Percent"] = counts["Count"] / counts["Denominator"] * 100
    return counts.rename(columns={"drama": "Drama", "stance": "Stance"})


def horizontal_bar(counts, title, axis="Theme"):
    if counts.empty:
        st.info("No coded records for the current filters.")
        return
    frame = counts.rename_axis(axis).reset_index(name="Count")
    frame = frame.sort_values("Count")
    fig = px.bar(frame, x="Count", y=axis, orientation="h", text="Count", title=title, color_discrete_sequence=["#245C85"])
    fig.update_layout(height=max(350, len(frame) * 39 + 125), margin=dict(l=12, r=12, t=60, b=10))
    st.plotly_chart(fig, use_container_width=True)


def percent_stance_chart(df, title):
    values = stance_rates_by_drama(df)
    if values.empty:
        st.info("No stance labels for the current filters.")
        return
    fig = px.bar(values, x="Drama", y="Percent", color="Stance", barmode="stack",
                 category_orders={"Stance": STANCES}, color_discrete_map=STANCE_COLORS,
                 hover_data=["Count", "Denominator"], title=title)
    fig.update_layout(yaxis_title="Share of relevant items with stance labels (%)", xaxis_title="", yaxis_range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)


def theme_heatmap(df, title):
    rates = theme_rates_by_drama(df)
    if rates.empty:
        st.info("No theme labels for this selection.")
        return
    fig = px.density_heatmap(rates, x="Theme", y="Drama", z="Percent", histfunc="sum", text_auto=".0f",
                             color_continuous_scale="Blues", title=title,
                             labels={"Percent": "% of relevant items"})
    fig.update_layout(xaxis_tickangle=-30, height=max(410, rates["Drama"].nunique() * 75 + 170))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Percent of theme-coded, beauty-relevant items for each drama/topic. Themes overlap; rows need not add to 100%.")


def theme_combinations_chart(df, title, max_rows=12):
    """Count common combinations only where theme coding exists."""
    coded = df[df["relevant"] & df["themes"].map(bool)]
    if coded.empty:
        st.info("No theme-coded records available for this selection.")
        return
    combos = coded["themes"].map(
        lambda themes: " + ".join(sorted({label_theme(t) for t in themes}))
    ).value_counts().head(max_rows)
    st.markdown(f"**{title}**")
    st.dataframe(combos.rename_axis("Theme combination").reset_index(name="Records"),
                 use_container_width=True, hide_index=True)
    st.caption(f"Theme-combination coverage: {len(coded):,} relevant records with assigned themes.")


def relevance_comparison(df, title):
    if df.empty:
        st.info("No records selected.")
        return
    counts = df.groupby("drama", as_index=False).agg(
        Collected=("relevant", "size"), Relevant=("relevant", "sum")
    )
    counts["Rate"] = counts["Relevant"] / counts["Collected"] * 100
    fig = px.bar(counts, x="drama", y="Rate", text=counts["Rate"].map(lambda x: f"{x:.1f}%"),
                 hover_data=["Collected", "Relevant"], title=title,
                 color_discrete_sequence=["#245C85"])
    fig.update_layout(yaxis_title="Beauty-relevant (%)", xaxis_title="Drama / topic",
                      yaxis_range=[0, 105], xaxis_tickangle=-25)
    st.plotly_chart(fig, use_container_width=True)


def manual_review_browser(data, key):
    """UI for reviewing predictions; never edits the source CSVs."""
    st.markdown("#### Inspect an individual record")
    if data.empty:
        st.info("No records match the current filters.")
        return
    visible = data.head(300).copy()
    choices = visible.index.to_list()
    idx = st.selectbox("Choose a record", choices, key=f"select_record_{key}",
                       format_func=lambda i: f"Row {i} | {str(visible.loc[i, 'drama'])[:40]} | {str(visible.loc[i, 'stance'])}")
    record = visible.loc[idx]
    st.markdown("**Original review / comment text**")
    st.write(str(record.get("text_display", "")))
    st.markdown("**Model coding**")
    st.write({"relevant": bool(record.get("relevant", False)),
              "stance": str(record.get("stance", "")),
              "themes": [label_theme(t) for t in record.get("themes", [])]})
    if pd.notna(record.get("stance_explanation", None)):
        with st.expander("Stance explanation"):
            st.write(str(record["stance_explanation"]))
    state_key = f"manual_checks_{key}"
    if state_key not in st.session_state:
        st.session_state[state_key] = {}
    review_id = str(record.get("review_id", idx)) if key == "mdl" else str(idx)
    status = st.selectbox("Manual review decision", ["Unreviewed", "Agree", "Disagree", "Unclear"],
                          key=f"manual_status_{key}_{review_id}")
    note = st.text_area("Reviewer notes", key=f"manual_note_{key}_{review_id}")
    if st.button("Save review decision (in this session)", key=f"save_manual_{key}"):
        st.session_state[state_key][review_id] = {
            "dataset": key, "record_id": review_id, "drama": record.get("drama", ""),
            "qwen_stance": record.get("stance", ""), "review_decision": status,
            "reviewer_note": note,
        }
        st.success("Decision saved in the current Streamlit session. Download to keep a copy.")
    if st.session_state[state_key]:
        checks = pd.DataFrame(st.session_state[state_key].values())
        st.download_button("Download manual-review decisions", checks.to_csv(index=False),
                           file_name=f"{key}_manual_review_decisions.csv", mime="text/csv",
                           key=f"review_export_{key}")
        st.caption("Decisions are not written to source CSV files. Download them before closing the session.")


def filtered_platform(data, key):
    options = sorted(data["drama"].dropna().unique())
    chosen = st.sidebar.multiselect(f"{key}: drama / topic", options, default=options, key=f"filter_{key}")
    return data[data["drama"].isin(chosen)].copy()


def data_explorer(df, key):
    if df.empty:
        st.info("No records match these filters.")
        return
    relevance = st.selectbox("Relevance", ["All", "Relevant", "Not relevant"], key=f"rel_{key}")
    stance = st.multiselect("Stance", STANCES, key=f"stance_{key}")
    all_themes = sorted({str(t) for row in df["themes"] for t in row})
    selected_themes = st.multiselect("Beauty themes", all_themes,
                                     format_func=label_theme, key=f"themes_{key}")
    query = st.text_input("Search review/comment text", key=f"search_{key}")
    out = df.copy()
    if relevance == "Relevant":
        out = out[out["relevant"]]
    elif relevance == "Not relevant":
        out = out[~out["relevant"]]
    if stance:
        out = out[out["stance"].isin(stance)]
    if selected_themes:
        out = out[out["themes"].map(lambda ts: any(t in ts for t in selected_themes))]
    if query:
        out = out[out["text_display"].str.contains(query, case=False, regex=False, na=False)]
    out["theme_labels"] = out["themes"].map(lambda a: ", ".join(map(label_theme, a)))
    cols = [c for c in ["platform", "drama", "release_year", "review_id", "overall_rating", "relevant", "stance", "theme_labels", "text_display", "stance_explanation"] if c in out]
    safe = out[cols]
    st.caption(f"{len(safe):,} matching records; table preview shows the first 300.")
    st.dataframe(safe.head(300), use_container_width=True, hide_index=True)
    st.download_button("Download filtered data", safe.to_csv(index=False).encode("utf-8"),
                       file_name=f"team6_{key}_filtered.csv", mime="text/csv", key=f"download_{key}")
    st.caption("For internal research only. Check platform terms and your ethics protocol before redistributing full user-generated text.")
    manual_review_browser(out, key)


try:
    mdl = load_mdl()
    reddit = load_reddit()
except (FileNotFoundError, ValueError, KeyError, AssertionError) as err:
    st.error(f"Could not load dataset: {err}")
    st.info("Run this script from the Team 6 project directory with `ao106_mdl` and `ao106_rq2` present. Original data files are never modified.")
    st.stop()

st.sidebar.header("Explore Team 6 datasets")
st.sidebar.caption("Each dataset can be filtered independently. The tabs update together.")
mdl_sub = filtered_platform(mdl, "MyDramaList")
reddit_sub = filtered_platform(reddit, "Curated Reddit")

overview, rq1, rq2, rq3, explore, methods = st.tabs([
    "Overview", "RQ1 · Beauty themes", "RQ2 · Audience responses",
    "RQ3 · Drama comparisons", "Explore data", "Data & limitations",
])

with overview:
    st.header("Dataset overview")
    st.write("How do online audiences discuss beauty standards in K-dramas? This dashboard uses MyDramaList reviews and a separately curated Reddit sample.")
    cols = st.columns(4)
    cols[0].metric("MDL reviews", f"{len(mdl_sub):,}")
    cols[1].metric("MDL beauty-relevant", f"{mdl_sub['relevant'].sum():,}")
    cols[2].metric("Curated Reddit comments", f"{len(reddit_sub):,}")
    cols[3].metric("Reddit beauty-relevant", f"{reddit_sub['relevant'].sum():,}")
    a, b = st.columns(2)
    for col, data, label in [(a, mdl_sub, "MyDramaList"), (b, reddit_sub, "Curated Reddit")]:
        with col:
            st.subheader(label)
            counts = data["drama"].value_counts()
            horizontal_bar(counts, "Collected records by drama / discussion", axis="Drama / topic")
            st.caption(f"Relevance rate within selection: {data['relevant'].mean():.1%}" if len(data) else "No records selected")
    st.subheader("Beauty relevance by drama / discussion category")
    rleft, rright = st.columns(2)
    with rleft:
        relevance_comparison(mdl_sub, "MyDramaList beauty-relevance rate")
    with rright:
        relevance_comparison(reddit_sub, "Curated Reddit beauty-relevance rate")
    st.info("The samples were collected differently, so differences in percentages describe these samples—not all users on either platform.")

with rq1:
    st.header("RQ1 · Which beauty standards are discussed most often?")
    st.write("Themes coded by Qwen in beauty-relevant records. One item may mention multiple themes. The expanded MDL batch may not have theme labels; theme percentages use only the coded subset.")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("MyDramaList")
        horizontal_bar(theme_counts(mdl_sub), "Most frequent MDL themes")
        theme_heatmap(mdl_sub, "Theme prevalence by drama (%)")
        theme_combinations_chart(mdl_sub, "Most common MDL theme combinations")
    with c2:
        st.subheader("Curated Reddit")
        horizontal_bar(theme_counts(reddit_sub), "Most frequent Reddit themes")
        theme_heatmap(reddit_sub, "Theme prevalence by discussion category (%)")
        theme_combinations_chart(reddit_sub, "Most common Reddit theme combinations")
    st.subheader("Cross-platform theme prevalence (% of theme-coded relevant items)")
    panels = []
    for label, dataset in [("MyDramaList", mdl_sub), ("Curated Reddit", reddit_sub)]:
        n = int((dataset["relevant"] & dataset["themes"].map(bool)).sum())
        if n:
            panels += [{"Platform": label, "Theme": theme, "Percent": count / n * 100, "Count": int(count), "N": n}
                       for theme, count in theme_counts(dataset).items()]
    if panels:
        fig = px.bar(pd.DataFrame(panels), x="Theme", y="Percent", color="Platform", barmode="group",
                     hover_data=["Count", "N"], color_discrete_map=PLATFORM_COLORS)
        fig.update_layout(xaxis_tickangle=-30, yaxis_title="Share of beauty-relevant records (%)")
        st.plotly_chart(fig, use_container_width=True)

with rq2:
    st.header("RQ2 · How do audiences respond to beauty standards?")
    st.write("Stance refers to **beauty norms**, not whether the reviewer liked the show.")
    a, b = st.columns(2)
    with a:
        st.subheader("MyDramaList")
        horizontal_bar(stance_counts(mdl_sub), "MDL audience stance", axis="Stance")
        percent_stance_chart(mdl_sub, "Stance by drama (%)")
    with b:
        st.subheader("Curated Reddit")
        horizontal_bar(stance_counts(reddit_sub), "Reddit audience stance", axis="Stance")
        percent_stance_chart(reddit_sub, "Stance by discussion category (%)")
    st.subheader("Audience stance across platforms (% of relevant items with a coded stance)")
    rows = []
    for label, df in [("MyDramaList", mdl_sub), ("Curated Reddit", reddit_sub)]:
        counts = stance_counts(df)
        denom = int(counts.sum())
        rows += [{"Platform": label, "Stance": s, "Percent": (counts[s] / denom * 100 if denom else 0), "Count": int(counts[s]), "N": denom} for s in STANCES]
    fig = px.bar(pd.DataFrame(rows), x="Platform", y="Percent", color="Stance", barmode="stack",
                 category_orders={"Stance": STANCES}, color_discrete_map=STANCE_COLORS,
                 hover_data=["Count", "N"])
    fig.update_layout(yaxis_range=[0, 100], yaxis_title="Share (%)", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("These are automated labels (except documented manual corrections). Platform comparisons are descriptive, not representative.")

with rq3:
    st.header("RQ3 · How do discussions differ across K-dramas released over the last decade?")
    st.write("Drama release year is used to organize titles. It is **not** the date when a review/comment was written.")
    st.subheader("MyDramaList · Five dramas (2009–2023)")
    valid_mdl = mdl_sub[mdl_sub["release_year"].notna()].copy()
    bydrama = valid_mdl.groupby(["release_year", "drama"], as_index=False).agg(Collected=("relevant", "size"), Beauty_relevant=("relevant", "sum"))
    if not bydrama.empty:
        bydrama["Relevance_percent"] = bydrama["Beauty_relevant"] / bydrama["Collected"] * 100
        fig = px.scatter(bydrama, x="release_year", y="Relevance_percent", size="Collected", color="drama", text="drama",
                         hover_data=["Collected", "Beauty_relevant"], title="Share of reviews mentioning beauty standards, by drama release year")
        fig.update_traces(textposition="top center")
        fig.update_layout(xaxis_title="Drama release year", yaxis_title="Beauty-relevant reviews (%)")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(bydrama.rename(columns={"release_year": "Release year", "drama": "Drama", "Beauty_relevant": "Beauty-relevant", "Relevance_percent": "Relevance (%)"}).round(1), hide_index=True, use_container_width=True)
    percent_stance_chart(valid_mdl, "Audience stance across selected MDL dramas (%)")
    theme_heatmap(valid_mdl, "Beauty-related themes across selected MDL dramas (%)")
    st.divider()
    st.subheader("Curated Reddit · Named-drama subset")
    st.write("Your Reddit sample includes **general K-drama discussion**, which cannot be assigned to one show's release year. It is excluded from release-year plots but remains available in RQ1 and RQ2.")
    named = reddit_sub[reddit_sub["release_year"].notna()]
    if named.empty:
        st.info("No named-drama Reddit comments selected.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            percent_stance_chart(named, "Reddit stance in named-drama discussions (%)")
        with c2:
            theme_heatmap(named, "Reddit themes in named-drama discussions (%)")
        named_stats = named.groupby(["release_year", "drama"], as_index=False).agg(Collected=("relevant", "size"), Beauty_relevant=("relevant", "sum"))
        st.dataframe(named_stats.rename(columns={"release_year": "Drama release year", "drama": "Drama", "Beauty_relevant": "Beauty-relevant"}), hide_index=True, use_container_width=True)
    st.warning("The five MDL dramas were selected intentionally, and the curated Reddit sample only has targeted coverage for some dramas. These patterns do not establish population-level or longitudinal trends.")

with explore:
    st.header("Explore coded reviews and discussions")
    left, right = st.tabs(["MyDramaList", "Curated Reddit"])
    with left:
        data_explorer(mdl_sub, "mdl")
    with right:
        data_explorer(reddit_sub, "reddit")

with methods:
    st.header("Data sources, coding, and limitations")
    st.markdown("""
**MyDramaList.** Reviews of five intentionally selected K-dramas released from 2009 to 2023. Qwen labeled whether a review discusses beauty standards; the relevant subset was classified for stance. Some theme labels may be missing for the expanded batch, so the **theme charts only count records with existing theme labels** and should not be described as complete theme coding of all relevant reviews.

**Curated Reddit.** A targeted sample of general K-drama discussions and discussions about *True Beauty* and *My ID Is Gangnam Beauty*. Qwen labeled relevance, themes, and stance. General discussions are not treated as being about one release year.

**Stance interpretation.** Critical, accepting, mixed, neutral, and unclear refer to attitudes toward beauty norms, not overall drama ratings. Automated predictions can be incorrect and require human validation.

**Sampling and ethics.** The samples have different collection strategies and are not representative of all viewers. English-language and self-selection biases apply. Reviewer/user handles are not displayed. Do not publicly republish full text without checking the project's ethics protocol and platform terms.

**Manual review.** The record browser lets teammates mark agree/disagree decisions and export a CSV. These decisions are session-local, not automatically applied to the research data.

**RQ3 interpretation.** Drama release year and comment publication year are different variables. The year-of-release comparisons here are cross-drama descriptive summaries, not measured changes in attitudes over time.
""")
    st.subheader("Dataset coverage")
    coverage = pd.DataFrame([
        {"Platform": "MyDramaList", "Collected": len(mdl), "Beauty-relevant": int(mdl["relevant"].sum()), "Stance coded": int(mdl[mdl["relevant"] & mdl["stance"].isin(STANCES)].shape[0]), "Theme-coded relevant": int(mdl[mdl["relevant"]]["themes"].map(bool).sum())},
        {"Platform": "Curated Reddit", "Collected": len(reddit), "Beauty-relevant": int(reddit["relevant"].sum()), "Stance coded": int(reddit[reddit["relevant"] & reddit["stance"].isin(STANCES)].shape[0]), "Theme-coded relevant": int(reddit[reddit["relevant"]]["themes"].map(bool).sum())},
    ])
    st.dataframe(coverage, use_container_width=True, hide_index=True)

st.divider()
st.caption("Team 6 · Exploratory research dashboard · Qwen-assisted classification with manual corrections where documented")
