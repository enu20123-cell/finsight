import json
import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis_service import analyze_business
from data_loader import DataValidationError, load_csv
from explainability import MODEL_PATH
from metrics import MetricsValidationError
from scoring import ScoringValidationError
from sba_experiment import calculate_sba_ml_score

DEMO_FILES = {
    "test_data.csv": "test_data.csv",
    "risky_business.csv": "risky_business.csv",
}

DEMO_SBA_FEATURES = {
    "Term": 84,
    "NoEmp": 8,
    "NewExist": 1,
    "CreateJob": 2,
    "RetainedJob": 8,
    "FranchiseCode": 0,
    "UrbanRural": 1,
    "RevLineCr": 0,
    "LowDoc": 0,
    "NAICS": 722511,
    "ApprovalFY": 2012,
    "DisbursementGross": 5000000,
    "GrAppv": 5000000,
    "SBA_Appv": 4250000,
}

RISK_COLORS = {"Низкий": "#2e7d32", "Средний": "#f9a825", "Высокий": "#c62828"}


def save_upload_to_csv(uploaded_file):
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp.write(uploaded_file.getvalue())
        return Path(tmp.name)


def render_score_gauge(score, risk_level):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": " / 100"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": RISK_COLORS.get(risk_level, "#1f2937")},
            "steps": [
                {"range": [0, 40], "color": "#f3d1d1"},
                {"range": [40, 70], "color": "#f6e3b4"},
                {"range": [70, 100], "color": "#cfe8cf"},
            ],
        },
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=20, b=20))
    return fig


def render_daily_chart(daily_data):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily_data["date"], y=daily_data["revenue"], name="Выручка", mode="lines"))
    fig.add_trace(go.Scatter(x=daily_data["date"], y=daily_data["expenses"], name="Расходы", mode="lines"))
    fig.add_trace(go.Scatter(x=daily_data["date"], y=daily_data["cash_balance"], name="Остаток", mode="lines", yaxis="y2"))
    fig.update_layout(
        height=340,
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        yaxis=dict(title="Выручка / Расходы"),
        yaxis2=dict(title="Остаток", overlaying="y", side="right"),
    )
    return fig


def render_benford_chart(benford):
    digits = list(range(1, 10))
    observed = [benford["observed_distribution"][str(d)] for d in digits]
    expected = [benford["expected_distribution"][str(d)] for d in digits]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=digits, y=observed, name="Наблюдаемое"))
    fig.add_trace(go.Scatter(x=digits, y=expected, name="Ожидаемое (Бенфорд)", mode="lines+markers"))
    fig.update_layout(
        height=280,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title="Первая цифра",
        yaxis_title="Доля",
    )
    return fig


def format_money(value):
    return f"{value:,.0f} KZT".replace(",", " ")


def format_days(value, unlimited):
    return "не ограничен" if unlimited else f"{value:.1f} дн."


def render_report(report, daily_data):
    metrics = report["metrics"]

    st.plotly_chart(render_score_gauge(report["clear_score"], report["risk_level"]), use_container_width=True)
    st.markdown(f"**Риск: {report['risk_level']}**")

    col1, col2, col3 = st.columns(3)
    col1.metric("Выручка за период", format_money(metrics["total_revenue"]))
    col2.metric("Расходы за период", format_money(metrics["total_expenses"]))
    col3.metric("Чистый поток", format_money(metrics["net_cash_flow"]))

    col4, col5, col6 = st.columns(3)
    buffer_display = "н/д" if metrics["cash_buffer_days"] is None else f"{metrics['cash_buffer_days']:.1f} дн."
    col4.metric("Денежный буфер", buffer_display)
    col5.metric("Runway", format_days(metrics["runway_days"], metrics["runway_is_unlimited"]))
    col6.metric("Волатильность выручки", f"{metrics['revenue_volatility_pct']:.1f}%")

    st.plotly_chart(render_daily_chart(daily_data), use_container_width=True)

    st.subheader("Причины")
    if report["reasons"]:
        for reason in report["reasons"]:
            st.markdown(f"- {reason['reason']} (−{reason['points']})")
    else:
        st.markdown("- Существенных факторов риска не обнаружено.")

    st.subheader("Рекомендации")
    for item in report["recommendations"]:
        st.markdown(f"- {item}")

    if report["data_quality"]["message"]:
        st.warning(report["data_quality"]["message"])

    st.subheader("Проверка качества данных (закон Бенфорда)")
    benford = report["benford_check"]
    if benford["status"] == "completed":
        st.plotly_chart(render_benford_chart(benford), use_container_width=True)
        flag = "требует внимания" if benford["suspicious_data_risk"] else "в норме"
        st.caption(f"benford_score: {benford['benford_score']:.4f} — {flag}")
    else:
        st.caption(benford.get("message", "Проверка не выполнена."))

    st.download_button(
        "Скачать JSON-отчёт",
        data=json.dumps(report, ensure_ascii=False, indent=2),
        file_name="clearscore_report.json",
        mime="application/json",
    )


def render_main_tab():
    st.subheader("Ежедневные данные бизнеса")
    uploaded_daily = st.file_uploader("CSV с date, revenue, expenses, cash_balance", type=["csv"], key="daily")
    demo_choice = st.selectbox("Или пример", ["—"] + list(DEMO_FILES.keys()))
    uploaded_transactions = st.file_uploader("CSV с отдельными операциями (столбец amount), опционально", type=["csv"], key="transactions")

    if st.button("Оценить финансовое состояние"):
        if uploaded_daily is not None:
            daily_path = save_upload_to_csv(uploaded_daily)
        elif demo_choice != "—":
            daily_path = Path(DEMO_FILES[demo_choice])
        else:
            st.error("Загрузите CSV-файл или выберите пример.")
            return

        try:
            daily_data = load_csv(daily_path)
        except DataValidationError as error:
            st.error(str(error))
            return

        transaction_amounts = None
        if uploaded_transactions is not None:
            transactions_df = pd.read_csv(uploaded_transactions)
            if "amount" not in transactions_df.columns:
                st.error("В файле операций должен быть столбец amount.")
                return
            transaction_amounts = transactions_df["amount"]

        try:
            report = analyze_business(daily_data, transaction_amounts)
        except (MetricsValidationError, ScoringValidationError, ValueError) as error:
            st.error(str(error))
            return

        render_report(report, daily_data)


def render_experimental_tab():
    st.caption("Отдельный исследовательский модуль на данных SBA. Не используется в основном ClearScore.")

    if not MODEL_PATH.is_file():
        st.warning("model.pkl не найден. Сначала выполните prepare_data.py и train.models.py.")

    with st.form("sba_form"):
        values = {}
        columns = st.columns(2)
        for index, (key, default) in enumerate(DEMO_SBA_FEATURES.items()):
            values[key] = columns[index % 2].number_input(key, value=float(default))
        transactions_file = st.file_uploader("CSV с отдельными операциями (столбец amount)", type=["csv"], key="sba_transactions")
        submitted = st.form_submit_button("Рассчитать экспериментальную SBA-оценку")

    if submitted:
        if transactions_file is None:
            st.error("Загрузите CSV с отдельными операциями.")
            return
        transactions_df = pd.read_csv(transactions_file)
        if "amount" not in transactions_df.columns:
            st.error("В файле операций должен быть столбец amount.")
            return

        try:
            report = calculate_sba_ml_score(transactions_df, values)
        except ValueError as error:
            st.error(str(error))
            return

        st.metric("SBA ClearScore (эксперимент)", f"{report['clear_score']} / 100")
        st.metric("Вероятность дефолта", f"{report['default_probability']:.2%}")
        st.metric("Штраф за аномалии Бенфорда", report["fraud_penalty"])

        st.subheader("Ключевые факторы (SHAP)")
        for factor in report["shap_explanations"]:
            st.markdown(f"- **{factor['feature']}** = {factor['value']}: {factor['effect']}")


st.set_page_config(page_title="ClearScore SME", layout="centered", initial_sidebar_state="collapsed")

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    padding-left: clamp(0.75rem, 4vw, 3rem);
    padding-right: clamp(0.75rem, 4vw, 3rem);
    max-width: 720px;
}
h1 {
    font-size: clamp(1.4rem, 5vw, 2.2rem) !important;
}
h2, .stSubheader {
    font-size: clamp(1.1rem, 4vw, 1.5rem) !important;
}
p, li, label, .stMarkdown {
    font-size: clamp(0.92rem, 2.4vw, 1rem);
}
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    width: 100%;
    min-height: 44px;
    font-size: 1rem;
    border-radius: 10px;
}
div[data-testid="stFileUploader"] section {
    padding: 0.75rem;
}
input, select, textarea {
    font-size: 16px !important;
}
div[data-testid="stMetric"] {
    background: rgba(127, 127, 127, 0.06);
    border-radius: 10px;
    padding: 0.5rem 0.75rem;
}
div[data-testid="stMetricValue"] {
    font-size: clamp(1rem, 3.5vw, 1.4rem);
}
.js-plotly-plot {
    max-width: 100%;
}
@media (max-width: 480px) {
    div[data-testid="stHorizontalBlock"] {
        gap: 0.5rem;
    }
}
</style>
""", unsafe_allow_html=True)

st.title("ClearScore SME")

tab_main, tab_experimental = st.tabs(["ClearScore", "SBA эксперимент"])
with tab_main:
    render_main_tab()
with tab_experimental:
    render_experimental_tab()
