"""Streamlit dashboard: Network Intrusion Detection on CIC-IDS2017.

Run from the project root:
    streamlit run src/dashboard.py
"""

import os
import sys

# main.py uses paths relative to the project root ("data", "models"), so run
# from there whatever directory streamlit was launched in.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import dashboard_core as core

st.set_page_config(page_title="Intrusion Detection Dashboard", page_icon="🛡️", layout="wide")
alt.data_transformers.disable_max_rows()

# Validated categorical palette (fixed order, never cycled).
CLASS_COLORS = {core.NEGATIVE: "#257de0", core.POSITIVE: "#f47230"}
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CLASS_SCALE = alt.Scale(domain=list(CLASS_COLORS), range=list(CLASS_COLORS.values()))


def fmt_int(n):
    return f"{int(n):,}"


def pct(x, digits=2):
    return f"{100 * x:.{digits}f}%"


def chart(c, height=None):
    if height:
        c = c.properties(height=height)
    st.altair_chart(c.configure_view(strokeWidth=0).configure_axis(gridOpacity=0.4),
                    width="stretch")


def safe_log(series):
    """log10(1 + x) for non-negative traffic values; negatives are clipped to 0."""
    return np.log10(1 + series.clip(lower=0))


# --------------------------------------------------------------------------
# Shared data (cached)
# --------------------------------------------------------------------------

with st.spinner("Rebuilding training sample with main.py (first load only)..."):
    DATA = core.training_data()
    MODEL = core.saved_model()

FEATURES = MODEL["feature_columns"]
IMPORTANCE = core.feature_importance()
TOP_FEATURES = IMPORTANCE["Feature"].tolist()
ATTACKS = sorted([l for l in DATA["labels"].unique() if l != core.NEGATIVE])
LABEL_ORDER = [core.NEGATIVE] + ATTACKS
LABEL_SCALE = alt.Scale(domain=LABEL_ORDER, range=SERIES[: len(LABEL_ORDER)])

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

st.sidebar.title("🛡️ IDS Dashboard")
st.sidebar.caption("CIC-IDS2017 · Binary intrusion detection")
PAGE = st.sidebar.radio(
    "Navigate",
    ["Overview", "Dataset Explorer", "Feature Analysis", "Model Performance", "Live Prediction"],
)
st.sidebar.divider()
st.sidebar.markdown(
    f"**Deployed model:** {MODEL['model_name']}  \n"
    f"**Features:** {len(FEATURES)}  \n"
    f"**Classes:** {' / '.join(MODEL['target_classes'])}"
)
st.sidebar.caption(f"Model file: `{core.main.MODEL_PATH}`")


# ==========================================================================
# 1. OVERVIEW
# ==========================================================================

def page_overview():
    st.title("Network Intrusion Detection - Case Study")
    st.markdown(
        "Machine-learning system that classifies network **flows** as **BENIGN** or "
        "**MALICIOUS** using 68 statistical flow features (packet sizes, inter-arrival "
        "times, TCP flags, throughput) from the **CIC-IDS2017** dataset: five working days "
        "of captured enterprise traffic with injected attacks."
    )

    scores = core.test_scores()
    m = core.metrics_at(DATA["y_test"], scores, 0.5)
    _, roc_auc = core.roc_frame(DATA["y_test"], scores)
    files = core.csv_files()
    size_gb = sum(os.path.getsize(f) for f in files) / 1e9

    c = st.columns(4)
    c[0].metric("CSV files (capture sessions)", len(files), f"{size_gb:.2f} GB raw")
    c[1].metric("Training sample (cleaned)", fmt_int(len(DATA["X"])), f"{fmt_int(DATA['raw_rows'])} sampled")
    c[2].metric("Model features", len(FEATURES))
    c[3].metric("Attack types in sample", len(ATTACKS))
    c = st.columns(4)
    c[0].metric("Best model", MODEL["model_name"])
    c[1].metric("Test accuracy", pct(m["Accuracy"]))
    c[2].metric("Malicious F1 score", pct(m["F1 Score"]))
    c[3].metric("ROC AUC", f"{roc_auc:.4f}")

    st.subheader("ML pipeline")
    steps = [
        ("1 · Load", "8 CSVs · first 50k rows each · random 5,000 per file"),
        ("2 · Clean", "Drop duplicates · ±inf → NaN · drop IDs, constant cols"),
        ("3 · Target", "BENIGN vs MALICIOUS (all attacks merged)"),
        ("4 · Split", "80 / 20 stratified · random_state = 42"),
        ("5 · Train", "LogReg · Decision Tree · Random Forest (balanced)"),
        ("6 · Deploy", "Median imputer → Scaler → best-F1 model (joblib)"),
    ]
    for col, (title, text) in zip(st.columns(len(steps)), steps):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)

    left, right = st.columns(2)
    with left:
        st.subheader("Class balance in training sample")
        counts = DATA["labels"].value_counts().rename_axis("Label").reset_index(name="Count")
        counts["Share"] = counts["Count"] / counts["Count"].sum()
        bars = alt.Chart(counts).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Label:N", sort="-x", title=None),
            x=alt.X("Count:Q", scale=alt.Scale(type="symlog"), title="Flows (symlog scale)"),
            color=alt.Color("Label:N", scale=LABEL_SCALE, legend=None),
            tooltip=["Label", alt.Tooltip("Count:Q", format=","), alt.Tooltip("Share:Q", format=".2%")],
        )
        text = bars.mark_text(align="left", dx=4).encode(text=alt.Text("Count:Q", format=","), color=alt.value("#666"))
        chart(bars + text, 260)
    with right:
        st.subheader("Model comparison (test F1)")
        results, best, _, _ = core.model_comparison()
        bars = alt.Chart(results).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Model:N", sort="-x", title=None),
            x=alt.X("F1 Score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Model:N", scale=alt.Scale(range=SERIES[:3]), legend=None),
            tooltip=[alt.Tooltip(c, format=".4f") if c != "Model" else c for c in results.columns],
        )
        text = bars.mark_text(align="left", dx=4).encode(text=alt.Text("F1 Score:Q", format=".4f"), color=alt.value("#666"))
        chart(bars + text, 260)

    st.subheader("Key findings")
    malicious_share = (DATA["y"] == core.POSITIVE).mean()
    detect = per_attack_detection(m["preds"])
    weakest = detect.sort_values("Detection rate").iloc[0]
    st.markdown(
        f"- **{MODEL['model_name']}** wins on malicious-class F1 ({pct(m['F1 Score'])}); tree models "
        f"clearly outperform Logistic Regression, whose precision collapses on this non-linear data.\n"
        f"- At threshold 0.5 the model raises **{fmt_int(m['cm'][0,1])} false alarms** and misses "
        f"**{fmt_int(m['cm'][1,0])} attacks** out of {fmt_int(len(DATA['y_test']))} test flows.\n"
        f"- The sample is imbalanced: only **{pct(malicious_share, 1)}** of flows are malicious, "
        f"so accuracy alone is misleading - F1 / recall on MALICIOUS are the decision metrics.\n"
        f"- Weakest detected attack in the test set: **{weakest['Label']}** "
        f"({pct(weakest['Detection rate'], 1)} of {int(weakest['Test flows'])} flows).\n"
        f"- Top predictive features: **{', '.join(TOP_FEATURES[:3])}**.\n"
        f"- Only the first 50k rows of each file are sampled, so several attack types never "
        f"reach training - see **Dataset Explorer → Training coverage** and test them in **Live Prediction**."
    )


def per_attack_detection(preds):
    test_labels = DATA["labels"].loc[DATA["y_test"].index]
    frame = pd.DataFrame({"Label": test_labels.values, "Flagged": preds == core.POSITIVE})
    out = frame.groupby("Label").agg(**{"Test flows": ("Flagged", "size"), "Flagged": ("Flagged", "sum")}).reset_index()
    out["Detection rate"] = out["Flagged"] / out["Test flows"]
    # For BENIGN the "detection rate" is the false-alarm rate.
    return out


# ==========================================================================
# 2. DATASET EXPLORER (full dataset)
# ==========================================================================

def page_dataset():
    st.title("Dataset Explorer")
    st.caption("Profile of **every row** of every CSV in `data/` (computed once, cached to disk).")

    with st.spinner("Scanning all CSV files (~2.8M rows). One-time step, then cached to disk..."):
        summary, labels, quality = core.full_dataset_profile(core.data_signature())

    days = summary["Day"].unique().tolist()
    chosen = st.multiselect("Filter capture days", days, default=days)
    summary = summary[summary["Day"].isin(chosen)]
    labels = labels[labels["Day"].isin(chosen)]
    quality = quality[quality["Capture"].isin(summary["Capture"])] if not quality.empty else quality
    if summary.empty:
        st.info("Select at least one day.")
        return

    total = summary["Records"].sum()
    malicious = summary["Malicious"].sum()
    c = st.columns(6)
    c[0].metric("Records", fmt_int(total))
    c[1].metric("Malicious", fmt_int(malicious), f"{100 * malicious / total:.1f}%", delta_color="off")
    c[2].metric("Attack types", labels.loc[labels["Label"] != core.NEGATIVE, "Label"].nunique())
    c[3].metric("Duplicate rows", fmt_int(summary["Duplicate rows"].sum()))
    c[4].metric("Missing values", fmt_int(summary["Missing values"].sum()))
    c[5].metric("Infinite values", fmt_int(summary["Infinite values"].sum()))

    tab1, tab2, tab3, tab4 = st.tabs(["Traffic composition", "Attack types", "Data quality", "Training coverage"])

    with tab1:
        long = summary.melt(id_vars=["Capture", "Day"], value_vars=["Benign", "Malicious"],
                            var_name="Class", value_name="Flows")
        long["Class"] = long["Class"].str.upper()
        st.subheader("Flows per capture session")
        normalise = st.toggle("Show as percentage", value=False)
        bars = alt.Chart(long).mark_bar().encode(
            y=alt.Y("Capture:N", sort=summary["Capture"].tolist(), title=None),
            x=alt.X("Flows:Q", stack="normalize" if normalise else "zero",
                    title="Share of flows" if normalise else "Flows",
                    axis=alt.Axis(format="%" if normalise else "~s")),
            color=alt.Color("Class:N", scale=CLASS_SCALE, legend=alt.Legend(orient="top", title=None)),
            tooltip=["Capture", "Class", alt.Tooltip("Flows:Q", format=",")],
        )
        chart(bars, 320)
        st.dataframe(summary.drop(columns=["File"]), hide_index=True, width="stretch")

    with tab2:
        attacks = labels[labels["Label"] != core.NEGATIVE].groupby("Label", as_index=False)["Count"].sum()
        log_scale = st.toggle("Log scale", value=True)
        st.subheader("Attack type frequency (full dataset)")
        bars = alt.Chart(attacks).mark_bar(cornerRadiusEnd=4, color=SERIES[1]).encode(
            y=alt.Y("Label:N", sort="-x", title=None),
            x=alt.X("Count:Q", scale=alt.Scale(type="log" if log_scale else "linear"), title="Flows"),
            tooltip=["Label", alt.Tooltip("Count:Q", format=",")],
        )
        text = bars.mark_text(align="left", dx=4, color="#666").encode(text=alt.Text("Count:Q", format=","))
        chart(bars + text, max(260, 26 * len(attacks)))

        st.subheader("Which attack appears in which capture")
        heat = alt.Chart(labels[labels["Label"] != core.NEGATIVE]).mark_rect(stroke="white", strokeWidth=2).encode(
            x=alt.X("Capture:N", title=None, axis=alt.Axis(labelAngle=-30)),
            y=alt.Y("Label:N", title=None),
            color=alt.Color("Count:Q", scale=alt.Scale(type="log", range=["#cce3fd", "#0e3d7e"]), title="Flows"),
            tooltip=["Capture", "Label", alt.Tooltip("Count:Q", format=",")],
        )
        chart(heat, max(260, 26 * len(attacks)))

    with tab3:
        st.subheader("Data quality issues by feature")
        if quality.empty:
            st.success("No missing or infinite values in the selected captures.")
        else:
            q = quality.groupby("Feature", as_index=False)[["Missing", "Infinite"]].sum()
            q = q.melt("Feature", var_name="Issue", value_name="Cells")
            q = q[q["Cells"] > 0]
            bars = alt.Chart(q).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("Feature:N", title=None),
                x=alt.X("Cells:Q", title="Affected cells"),
                color=alt.Color("Issue:N", scale=alt.Scale(domain=["Missing", "Infinite"], range=SERIES[2:4]),
                                legend=alt.Legend(orient="top", title=None)),
                yOffset="Issue:N",
                tooltip=["Feature", "Issue", alt.Tooltip("Cells:Q", format=",")],
            )
            chart(bars, 200)
            st.caption("Training handles these by converting ±inf to NaN and imputing with the median.")
        dup = summary[["Capture", "Records", "Duplicate rows"]].copy()
        dup["Duplicate %"] = (100 * dup["Duplicate rows"] / dup["Records"]).round(2)
        st.subheader("Exact duplicate rows per capture")
        bars = alt.Chart(dup).mark_bar(cornerRadiusEnd=4, color=SERIES[6]).encode(
            y=alt.Y("Capture:N", sort="-x", title=None),
            x=alt.X("Duplicate %:Q", title="Duplicate rows (%)"),
            tooltip=["Capture", alt.Tooltip("Duplicate rows:Q", format=","), "Duplicate %"],
        )
        chart(bars, 280)

    with tab4:
        st.subheader("Do all attack types reach the training sample?")
        full_counts = labels.groupby("Label", as_index=False)["Count"].sum().rename(columns={"Count": "Full dataset"})
        sample_counts = DATA["labels"].str.lower().value_counts()
        full_counts["Training sample"] = full_counts["Label"].str.lower().map(sample_counts).fillna(0).astype(int)
        full_counts["In training?"] = np.where(full_counts["Training sample"] > 0, "✅ Yes", "❌ No")
        full_counts = full_counts.sort_values("Full dataset", ascending=False)
        missing = full_counts[(full_counts["Training sample"] == 0)]
        c = st.columns(3)
        c[0].metric("Labels in full data", len(full_counts))
        c[1].metric("Labels seen in training", int((full_counts["Training sample"] > 0).sum()))
        c[2].metric("Unseen malicious flows", fmt_int(missing["Full dataset"].sum()))
        st.dataframe(full_counts, hide_index=True, width="stretch")
        st.warning(
            "`main.py` reads only the first 50,000 rows of each file, then samples 5,000. "
            "Attacks recorded later in a capture (e.g. DoS Hulk, Infiltration, SQL Injection) "
            "are never seen. Use **Live Prediction → Score rows from a data file** to test "
            "how the model generalises to them."
        )


# ==========================================================================
# 3. FEATURE ANALYSIS (training sample)
# ==========================================================================

def page_features():
    st.title("Feature Analysis")
    st.caption(f"Exploratory analysis of the cleaned training sample ({fmt_int(len(DATA['X']))} flows, {len(FEATURES)} features).")

    chosen = st.multiselect("Traffic labels to include", LABEL_ORDER, default=LABEL_ORDER)
    if not chosen:
        st.info("Select at least one label.")
        return
    mask = DATA["labels"].isin(chosen)
    X = DATA["X"].loc[mask]
    frame = X.assign(Target=DATA["y"].loc[mask], Label=DATA["labels"].loc[mask])

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["Distribution", "By attack type", "Correlation", "Feature vs feature", "Statistics"])

    with tab1:
        c1, c2, c3 = st.columns([3, 1, 1])
        feature = c1.selectbox("Feature", TOP_FEATURES, index=0, help="Ordered by model importance")
        log = c2.toggle("log10(1+x)", value=True)
        density = c3.toggle("Normalise per class", value=True)
        bins = st.slider("Bins", 10, 100, 40)
        values = safe_log(frame[feature]) if log else frame[feature]
        values = values.dropna()
        edges = np.histogram_bin_edges(values, bins=bins)
        rows = []
        for cls, grp in values.groupby(frame.loc[values.index, "Target"]):
            counts, _ = np.histogram(grp, bins=edges)
            share = counts / max(counts.sum(), 1)
            rows += [{"Target": cls, "start": edges[i], "end": edges[i + 1], "Flows": counts[i], "Share": share[i]}
                     for i in range(len(counts))]
        hist = pd.DataFrame(rows)
        y_field = "Share" if density else "Flows"
        bars = alt.Chart(hist).mark_bar(opacity=0.65, binSpacing=0).encode(
            x=alt.X("start:Q", title=f"log10(1 + {feature})" if log else feature),
            x2="end:Q",
            y=alt.Y(f"{y_field}:Q", stack=None, axis=alt.Axis(format="%" if density else "~s")),
            color=alt.Color("Target:N", scale=CLASS_SCALE, legend=alt.Legend(orient="top", title=None)),
            tooltip=["Target", alt.Tooltip("start:Q", format=".3f"), alt.Tooltip("end:Q", format=".3f"),
                     alt.Tooltip("Flows:Q", format=","), alt.Tooltip("Share:Q", format=".2%")],
        )
        chart(bars, 340)
        rank = TOP_FEATURES.index(feature) + 1
        st.caption(f"**{feature}** is ranked #{rank} of {len(FEATURES)} by {MODEL['model_name']} importance "
                   f"({IMPORTANCE.loc[rank - 1, 'Importance']:.4f}).")

    with tab2:
        feature = st.selectbox("Feature ", TOP_FEATURES, index=1, key="box_feature")
        sample = frame.groupby("Label", group_keys=False).apply(lambda g: g.sample(min(len(g), 3000), random_state=1))
        sample = sample.assign(Value=safe_log(sample[feature]))
        box = alt.Chart(sample).mark_boxplot(size=26, outliers={"size": 8, "opacity": 0.3}).encode(
            x=alt.X("Label:N", sort=LABEL_ORDER, title=None, axis=alt.Axis(labelAngle=-20)),
            y=alt.Y("Value:Q", title=f"log10(1 + {feature})"),
            color=alt.Color("Label:N", scale=LABEL_SCALE, legend=None),
        )
        chart(box, 380)
        med = frame.groupby("Label")[feature].median().reindex([l for l in LABEL_ORDER if l in chosen])
        st.dataframe(med.rename("Median").to_frame().T, width="stretch")

    with tab3:
        c1, c2 = st.columns(2)
        n = c1.slider("Top-N important features", 5, 30, 15)
        threshold = c2.slider("Flag pairs with |r| ≥", 0.80, 1.00, 0.95, 0.01)
        cols = TOP_FEATURES[:n]
        corr = X[cols].corr().fillna(0)
        long = corr.reset_index().melt("index", var_name="B", value_name="r").rename(columns={"index": "A"})
        heat = alt.Chart(long).mark_rect().encode(
            x=alt.X("A:N", sort=cols, title=None, axis=alt.Axis(labelAngle=-45, labelLimit=140)),
            y=alt.Y("B:N", sort=cols, title=None, axis=alt.Axis(labelLimit=160)),
            color=alt.Color("r:Q", scale=alt.Scale(domain=[-1, 0, 1], range=["#ec4647", "#efefef", "#257de0"]),
                            title="Pearson r"),
            tooltip=["A", "B", alt.Tooltip("r:Q", format=".3f")],
        )
        chart(heat, 520)
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
        pairs = upper[upper.abs() >= threshold].sort_values(key=abs, ascending=False)
        st.markdown(f"**{len(pairs)} highly correlated pairs** (redundant features - candidates for removal):")
        st.dataframe(pairs.rename("r").reset_index().rename(columns={"level_0": "Feature A", "level_1": "Feature B"}),
                     hide_index=True, width="stretch")

    with tab4:
        c1, c2, c3 = st.columns(3)
        fx = c1.selectbox("X axis", TOP_FEATURES, index=0)
        fy = c2.selectbox("Y axis", TOP_FEATURES, index=1)
        n_points = c3.slider("Points", 500, 10000, 4000, 500)
        pts = frame.sample(min(n_points, len(frame)), random_state=7)
        pts = pts.assign(X=safe_log(pts[fx]), Y=safe_log(pts[fy]))
        scatter = alt.Chart(pts).mark_circle(size=40, opacity=0.6, stroke="white", strokeWidth=0.5).encode(
            x=alt.X("X:Q", title=f"log10(1 + {fx})"),
            y=alt.Y("Y:Q", title=f"log10(1 + {fy})"),
            color=alt.Color("Target:N", scale=CLASS_SCALE, legend=alt.Legend(orient="top", title=None)),
            tooltip=["Label", alt.Tooltip(fx, format=",.2f"), alt.Tooltip(fy, format=",.2f")],
        ).interactive()
        chart(scatter, 460)

    with tab5:
        picked = st.multiselect("Features", FEATURES, default=TOP_FEATURES[:8])
        if picked:
            stats = frame.groupby("Target")[picked].agg(["mean", "median", "std"]).T
            stats.index.names = ["Feature", "Statistic"]
            if {core.NEGATIVE, core.POSITIVE} <= set(stats.columns):
                stats["Malicious / Benign"] = stats[core.POSITIVE] / stats[core.NEGATIVE].replace(0, np.nan)
            st.dataframe(stats.style.format("{:,.2f}"), width="stretch")
        st.download_button("Download filtered sample (CSV)", frame.to_csv(index=False).encode(),
                           "training_sample_filtered.csv", "text/csv")


# ==========================================================================
# 4. MODEL PERFORMANCE
# ==========================================================================

def page_model():
    st.title("Model Performance")
    y_test = DATA["y_test"]
    scores = core.test_scores()

    st.subheader("Candidate model comparison")
    with st.spinner("Retraining the three candidate models with main.train_models..."):
        results, best, seconds, log = core.model_comparison()
    st.caption(f"Retrained on {fmt_int(len(DATA['X_train']))} flows, evaluated on "
               f"{fmt_int(len(y_test))} held-out flows in {seconds:.1f}s. Selection rule: best malicious F1 → **{best}**.")
    long = results.melt("Model", var_name="Metric", value_name="Score")
    bars = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Metric:N", title=None, sort=["Accuracy", "Precision", "Recall", "F1 Score"]),
        xOffset=alt.XOffset("Model:N", sort=results["Model"].tolist()),
        y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Model:N", scale=alt.Scale(domain=results["Model"].tolist(), range=SERIES[:3]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".4f")],
    )
    left, right = st.columns([3, 2])
    with left:
        chart(bars, 300)
    with right:
        st.dataframe(results.style.format({c: "{:.4f}" for c in results.columns if c != "Model"})
                     .highlight_max(subset=results.columns[1:], color="#cce3fd"),
                     hide_index=True, width="stretch")
        with st.expander("Training console log"):
            st.code(DATA["log"] + log, language="text")

    st.divider()
    st.subheader(f"Deployed model deep dive - {MODEL['model_name']}")
    threshold = st.slider("Decision threshold on P(MALICIOUS)", 0.01, 0.99, 0.50, 0.01,
                          help="Lower → catch more attacks but more false alarms. Higher → fewer false alarms.")
    m = core.metrics_at(y_test, scores, threshold)
    base = core.metrics_at(y_test, scores, 0.5)
    c = st.columns(5)
    for col, key in zip(c, ["Accuracy", "Precision", "Recall", "F1 Score", "False positive rate"]):
        delta = m[key] - base[key]
        col.metric(key, pct(m[key]), f"{100 * delta:+.2f} pts vs 0.5" if abs(delta) > 1e-9 else None,
                   delta_color="inverse" if key == "False positive rate" else "normal")

    roc, roc_auc = core.roc_frame(y_test, scores)
    pr, pr_auc = core.pr_frame(y_test, scores)
    current_fpr, current_tpr = m["False positive rate"], m["Recall"]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Confusion matrix**")
        cm = m["cm"]
        names = [core.NEGATIVE, core.POSITIVE]
        cells = pd.DataFrame([{"Actual": names[i], "Predicted": names[j], "Flows": int(cm[i, j]),
                               "Rate": cm[i, j] / cm[i].sum()} for i in range(2) for j in range(2)])
        base_chart = alt.Chart(cells).encode(
            x=alt.X("Predicted:N", sort=names), y=alt.Y("Actual:N", sort=names))
        heat = base_chart.mark_rect(stroke="white", strokeWidth=2).encode(
            color=alt.Color("Rate:Q", scale=alt.Scale(domain=[0, 1], range=["#cce3fd", "#0e3d7e"]), legend=None),
            tooltip=["Actual", "Predicted", alt.Tooltip("Flows:Q", format=","), alt.Tooltip("Rate:Q", format=".2%")])
        text = base_chart.mark_text(fontSize=16, fontWeight="bold").encode(
            text=alt.Text("Flows:Q", format=","),
            color=alt.condition(alt.datum.Rate > 0.5, alt.value("white"), alt.value("#191919")))
        chart(heat + text, 280)
    with c2:
        st.markdown(f"**ROC curve** · AUC = {roc_auc:.4f}")
        line = alt.Chart(roc).mark_line(strokeWidth=2, color=SERIES[0], interpolate="step-after").encode(
            x=alt.X("FPR:Q", title="False positive rate"), y=alt.Y("TPR:Q", title="True positive rate"),
            tooltip=[alt.Tooltip("FPR:Q", format=".4f"), alt.Tooltip("TPR:Q", format=".4f"),
                     alt.Tooltip("Threshold:Q", format=".3f")])
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="#9c9c9c").encode(x="x", y="y")
        point = alt.Chart(pd.DataFrame({"FPR": [current_fpr], "TPR": [current_tpr]})).mark_point(
            size=120, filled=True, color=SERIES[1], stroke="white", strokeWidth=2).encode(x="FPR", y="TPR")
        chart(diag + line + point, 280)
    with c3:
        st.markdown(f"**Precision-Recall curve** · AUC = {pr_auc:.4f}")
        line = alt.Chart(pr).mark_line(strokeWidth=2, color=SERIES[2]).encode(
            x=alt.X("Recall:Q"), y=alt.Y("Precision:Q", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("Recall:Q", format=".4f"), alt.Tooltip("Precision:Q", format=".4f")])
        point = alt.Chart(pd.DataFrame({"Recall": [m["Recall"]], "Precision": [m["Precision"]]})).mark_point(
            size=120, filled=True, color=SERIES[1], stroke="white", strokeWidth=2).encode(x="Recall", y="Precision")
        chart(line + point, 280)
    st.caption("Orange dot = current threshold.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Predicted probability by true class**")
        dist = pd.DataFrame({"Score": scores, "Actual": y_test.values})
        hist = alt.Chart(dist).mark_bar(opacity=0.7, binSpacing=0).encode(
            x=alt.X("Score:Q", bin=alt.Bin(maxbins=40), title="P(MALICIOUS)"),
            y=alt.Y("count():Q", scale=alt.Scale(type="symlog"), title="Flows (symlog)", stack=None),
            color=alt.Color("Actual:N", scale=CLASS_SCALE, legend=alt.Legend(orient="top", title=None)),
            tooltip=["Actual", alt.Tooltip("count():Q", title="Flows")])
        rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(strokeDash=[4, 4], strokeWidth=2).encode(x="t:Q")
        chart(hist + rule, 300)
    with c2:
        st.markdown("**Detection rate per traffic type (test set)**")
        det = per_attack_detection(m["preds"])
        det["Metric"] = np.where(det["Label"] == core.NEGATIVE, "False alarm rate", "Detection rate")
        bars = alt.Chart(det).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Label:N", sort=LABEL_ORDER, title=None),
            x=alt.X("Detection rate:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"),
                    title="Flagged as MALICIOUS"),
            color=alt.Color("Label:N", scale=LABEL_SCALE, legend=None),
            tooltip=["Label", "Metric", "Test flows", "Flagged", alt.Tooltip("Detection rate:Q", format=".2%")])
        text = bars.mark_text(align="left", dx=4, color="#666").encode(text=alt.Text("Detection rate:Q", format=".1%"))
        chart(bars + text, 300)
        st.caption("For BENIGN this is the false-alarm rate.")

    st.subheader("Feature importance")
    top_n = st.slider("Show top features", 5, len(FEATURES), 20)
    imp = IMPORTANCE.head(top_n)
    imp = imp.assign(Cumulative=IMPORTANCE["Importance"].cumsum().head(top_n))
    bars = alt.Chart(imp).mark_bar(cornerRadiusEnd=4, color=SERIES[0]).encode(
        y=alt.Y("Feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
        x=alt.X("Importance:Q", title="Mean decrease in impurity"),
        tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f"), alt.Tooltip("Cumulative:Q", format=".1%")])
    chart(bars, max(260, 20 * top_n))
    n80 = int((IMPORTANCE["Importance"].cumsum() < 0.8).sum()) + 1
    st.caption(f"{n80} of {len(FEATURES)} features carry 80% of total importance.")

    st.subheader("Misclassified test flows")
    wrong = m["preds"] != y_test.values
    errors = DATA["X_test"].loc[wrong, TOP_FEATURES[:8]].copy()
    errors.insert(0, "P(MALICIOUS)", scores[wrong].round(3))
    errors.insert(0, "Predicted", m["preds"][wrong])
    errors.insert(0, "True label", DATA["labels"].loc[errors.index])
    st.caption(f"{wrong.sum()} errors at threshold {threshold:.2f}.")
    st.dataframe(errors, width="stretch")


# ==========================================================================
# 5. LIVE PREDICTION
# ==========================================================================

def verdict(score, threshold):
    label = core.POSITIVE if score >= threshold else core.NEGATIVE
    icon = "🚨" if label == core.POSITIVE else "✅"
    (st.error if label == core.POSITIVE else st.success)(
        f"{icon} **{label}** · P(MALICIOUS) = {score:.3f} (threshold {threshold:.2f})")
    st.progress(float(score))


def page_predict():
    st.title("Live Prediction")
    threshold = st.slider("Decision threshold", 0.01, 0.99, 0.50, 0.01)
    tab1, tab2, tab3 = st.tabs(["Inspect a test flow", "Score rows from a data file", "Upload CSV"])

    with tab1:
        c1, c2 = st.columns([2, 1])
        label = c1.selectbox("Pick a flow of type", ["Any"] + LABEL_ORDER)
        pool = DATA["X_test"].index
        if label != "Any":
            pool = pool[DATA["labels"].loc[pool].values == label]
        if "flow_idx" not in st.session_state or st.session_state.get("flow_label") != label:
            st.session_state.flow_idx = int(np.random.choice(pool))
            st.session_state.flow_label = label
        if c2.button("🎲 Random flow", width="stretch"):
            st.session_state.flow_idx = int(np.random.choice(pool))
        idx = st.session_state.flow_idx
        record = DATA["X_test"].loc[[idx], FEATURES]

        st.markdown(f"**True label:** `{DATA['labels'].loc[idx]}` · test-set row id {idx}")
        st.markdown("**What-if:** edit the most important features and watch the prediction change.")
        edited = record.copy()
        cols = st.columns(4)
        for i, feat in enumerate(TOP_FEATURES[:8]):
            edited[feat] = cols[i % 4].number_input(feat, value=float(record[feat].iloc[0]), key=f"wi_{idx}_{feat}",
                                                    format="%.2f")
        score, _ = core.predict_frame(edited)
        verdict(float(score[0]), threshold)

        medians = DATA["X"].groupby(DATA["y"])[TOP_FEATURES[:10]].median().T
        compare = medians.assign(**{"This flow": edited[TOP_FEATURES[:10]].iloc[0].values})
        st.markdown("**This flow vs class medians (top-10 features)**")
        st.dataframe(compare.style.format("{:,.2f}"), width="stretch")

    with tab2:
        st.caption("Score any slice of the raw CSVs - including rows `main.py` never sampled, "
                   "which may contain attack types the model has never seen.")
        files = core.csv_files()
        c1, c2, c3 = st.columns([3, 1, 1])
        path = c1.selectbox("Data file", files, format_func=core.short_name)
        offset = c2.number_input("Start row", 0, 3_000_000, 100_000, 10_000)
        nrows = c3.number_input("Rows", 100, 50_000, 5_000, 1_000)
        if st.button("Score rows", type="primary"):
            with st.spinner("Reading and scoring..."):
                try:
                    df = pd.read_csv(path, skiprows=range(1, int(offset) + 1), nrows=int(nrows), low_memory=False)
                except pd.errors.EmptyDataError:
                    df = pd.DataFrame()
            if df.empty:
                st.warning("No rows at that offset - the file is shorter.")
            else:
                st.session_state.scored = (core.short_name(path), int(offset), df)
        if "scored" in st.session_state:
            name, off, df = st.session_state.scored
            st.markdown(f"Scored **{len(df):,}** rows of *{name}* starting at row {off:,}.")
            show_batch_results(df, threshold)

    with tab3:
        st.caption("Upload flows in CIC-IDS2017 CSV format. Missing feature columns are median-imputed. "
                   "If a `Label` column exists, accuracy is reported.")
        upload = st.file_uploader("CSV file", type="csv")
        if upload is not None:
            show_batch_results(pd.read_csv(upload, low_memory=False), threshold)


def show_batch_results(df, threshold):
    scores, missing = core.predict_frame(df)
    if missing:
        st.warning(f"{len(missing)} feature columns missing and imputed: {', '.join(missing[:10])}"
                   + (" ..." if len(missing) > 10 else ""))
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    out.insert(0, "P(MALICIOUS)", scores.round(4))
    out.insert(0, "Prediction", np.where(scores >= threshold, core.POSITIVE, core.NEGATIVE))

    flagged = (out["Prediction"] == core.POSITIVE).sum()
    c = st.columns(4)
    c[0].metric("Rows scored", fmt_int(len(out)))
    c[1].metric("Flagged MALICIOUS", fmt_int(flagged), f"{100 * flagged / len(out):.1f}%", delta_color="off")

    if "Label" in out.columns:
        truth_label = out["Label"].map(core.clean_label)
        truth = np.where(truth_label.str.upper() == core.NEGATIVE, core.NEGATIVE, core.POSITIVE)
        m = core.metrics_at(pd.Series(truth), scores, threshold)
        c[2].metric("Accuracy vs Label", pct(m["Accuracy"]))
        c[3].metric("Attack recall", pct(m["Recall"]) if (truth == core.POSITIVE).any() else "n/a")

        per = pd.DataFrame({"Label": truth_label, "Flagged": out["Prediction"] == core.POSITIVE})
        per = per.groupby("Label").agg(Rows=("Flagged", "size"), Flagged=("Flagged", "sum")).reset_index()
        per["Flagged %"] = per["Flagged"] / per["Rows"]
        seen = set(DATA["labels"].str.lower())
        per["Seen in training"] = np.where(per["Label"].str.lower().isin(seen), "Yes", "No")
        st.markdown("**Flag rate per true label**")
        bars = alt.Chart(per).mark_bar(cornerRadiusEnd=4).encode(
            y=alt.Y("Label:N", sort="-x", title=None),
            x=alt.X("Flagged %:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Flagged as MALICIOUS"),
            color=alt.Color("Seen in training:N", scale=alt.Scale(domain=["Yes", "No"], range=SERIES[:2]),
                            legend=alt.Legend(orient="top")),
            tooltip=["Label", "Rows", "Flagged", alt.Tooltip("Flagged %:Q", format=".2%"), "Seen in training"])
        chart(bars, max(160, 40 * len(per)))

    hist = alt.Chart(pd.DataFrame({"Score": scores})).mark_bar(color=SERIES[0], binSpacing=0).encode(
        x=alt.X("Score:Q", bin=alt.Bin(maxbins=40), title="P(MALICIOUS)"),
        y=alt.Y("count():Q", scale=alt.Scale(type="symlog"), title="Rows (symlog)"))
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(strokeDash=[4, 4], strokeWidth=2).encode(x="t:Q")
    chart(hist + rule, 220)

    st.dataframe(out.head(1000), width="stretch")
    st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode(), "predictions.csv", "text/csv")


PAGES = {
    "Overview": page_overview,
    "Dataset Explorer": page_dataset,
    "Feature Analysis": page_features,
    "Model Performance": page_model,
    "Live Prediction": page_predict,
}
PAGES[PAGE]()
