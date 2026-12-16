import runpy
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

def _truthy(val) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return False
    return str(val).strip().lower() in {"1", "true", "yes", "y"}

def render_dataset1_tab():
    st.header("📊 Longitudinal Cross-Era Analysis & LDA vs. Qwen Validation (n = 4,500)")
    st.caption("Stratified random sample across three K-Drama eras (1,500 comments per era) — Dataset 1 (Reddit).")
    qwen_4500_path = Path("dataset1_reddit/pure_qwen_output_4500.csv")
    if qwen_4500_path.exists():
        q4500 = pd.read_csv(qwen_4500_path)
        eras_order = ["Era 1 (2009-2015)", "Era 2 (2016-2020)", "Era 3 (2021+)"]
        q4500["is_beauty"] = q4500["is_beauty_discourse"].apply(_truthy)
        qwen_rates = [round(q4500[q4500["era"] == e]["is_beauty"].mean() * 100, 2) for e in eras_order]
        comp_df = pd.DataFrame({
            "Era": eras_order * 2,
            "Method": ["Pure LDA (Keyword-Seeded Topics)"] * 3 + ["Pure Qwen (Zero-Shot LLM)"] * 3,
            "Prevalence (%)": [2.14, 11.36, 2.17] + qwen_rates
        })
        st.subheader("1. Methodological Comparison: Pure LDA vs. Pure Qwen")
        fig_comp = px.bar(comp_df, x="Era", y="Prevalence (%)", color="Method", barmode="group", text="Prevalence (%)", color_discrete_sequence=["#95A5A6", "#1F4E78"])
        fig_comp.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_comp.update_layout(yaxis_range=[0, 21], legend_title_text="")
        st.plotly_chart(fig_comp, use_container_width=True)
        c_left, c_right = st.columns(2)
        beauty_sub = q4500[q4500["is_beauty"]].copy()
        with c_left:
            st.subheader("2. Audience Stance Shift (%)")
            stance_ct = pd.crosstab(beauty_sub["era"], beauty_sub["stance_toward_beauty_norms"], normalize="index").reindex(eras_order) * 100
            fig_stance = px.bar(stance_ct.reset_index().melt(id_vars="era", var_name="Stance", value_name="Share (%)"), x="era", y="Share (%)", color="Stance", barmode="stack")
            st.plotly_chart(fig_stance, use_container_width=True)
        with c_right:
            st.subheader("3. Primary Thematic Focus (%)")
            focus_ct = pd.crosstab(beauty_sub["era"], beauty_sub["primary_focus"], normalize="index").reindex(eras_order) * 100
            fig_focus = px.bar(focus_ct.reset_index().melt(id_vars="era", var_name="Focus", value_name="Share (%)"), x="era", y="Share (%)", color="Focus", barmode="stack")
            st.plotly_chart(fig_focus, use_container_width=True)

    quotes_path = Path("dataset1_reddit/top_qwen_beauty_quotes_by_era.csv")
    if quotes_path.exists():
        st.subheader("4. Interactive Explorer: Top 75 Representative Quotes by Era")
        q_df = pd.read_csv(quotes_path)
        f1, f2 = st.columns(2)
        era_filter = f1.selectbox("Filter Quotes by Era", ["All"] + list(q_df["era"].unique()))
        stance_filter = f2.selectbox("Filter Quotes by Stance", ["All"] + list(q_df["stance_toward_beauty_norms"].unique()))
        sub_q = q_df.copy()
        if era_filter != "All":
            sub_q = sub_q[sub_q["era"] == era_filter]
        if stance_filter != "All":
            sub_q = sub_q[sub_q["stance_toward_beauty_norms"] == stance_filter]
        st.dataframe(sub_q, use_container_width=True, hide_index=True)

_orig_tabs = st.tabs
_injected = False
def _patched_tabs(tabs_list, *args, **kwargs):
    global _injected
    if not _injected and isinstance(tabs_list, (list, tuple)) and len(tabs_list) >= 3:
        _injected = True
        created = _orig_tabs(list(tabs_list) + ["Cross-era LDA vs. Qwen (n=4,500)"], *args, **kwargs)
        with created[-1]:
            render_dataset1_tab()
        return created[:-1]
    return _orig_tabs(tabs_list, *args, **kwargs)

st.tabs = _patched_tabs
try:
    runpy.run_path("review_beauty_results.py", run_name="__main__")
finally:
    st.tabs = _orig_tabs
