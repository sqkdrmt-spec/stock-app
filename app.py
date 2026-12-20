"""주식 종합 신호 웹앱 (Streamlit) - 폰 브라우저에서 앱처럼 사용"""
import os

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import stock_signal as ss

st.set_page_config(page_title="주식 신호", page_icon="📈", layout="centered")

PRESETS = {"IREN": "IREN (아이렌)", "005930": "삼성전자"}


@st.cache_data(ttl=1800, show_spinner=False)
def run_build(ticker: str, use_news: bool, mode: str, has_key: bool):
    ss.set_mode(mode)
    return ss.build(ticker, use_news)


def render(t, df, info, news, heads, prof, mode, use_bt):
    ss.set_mode(mode)
    last = df.iloc[-1]
    sig = last["SIGNAL"]
    color = "#d62728" if "매수" in sig else ("#1f77b4" if "매도" in sig else "#6c757d")  # 한국식: 매수=빨강

    st.markdown(f"### {prof['name']} ({t})")
    st.markdown(
        f"<div style='background:{color};color:white;padding:16px;border-radius:14px;text-align:center'>"
        f"<div style='font-size:18px'>{sig}</div>"
        f"<div style='font-size:44px;font-weight:700;line-height:1.2'>{int(last['SCORE']):+d}"
        f"<span style='font-size:18px;font-weight:400'> / ±10</span></div></div>",
        unsafe_allow_html=True,
    )
    st.caption(f"{df.index[-1].date()} 기준 · 종가 {last['Close']:,.2f} · {ss.MODE_NAME[mode]} "
               f"(매수 ≥ {ss.BUY_TH:+d}, 매도 ≤ {ss.SELL_TH:+d})")

    c1, c2, c3 = st.columns(3)
    c1.metric(f"기술적 (±{ss.TECH_MAX:g})", f"{last['TECH']:+.1f}")
    c2.metric(f"매크로 (±{ss.MACRO_W:g})", f"{last['MACRO']:+.1f}")
    c3.metric(f"뉴스 (±{ss.NEWS_W:g})", f"{last['NEWS']:+.1f}")

    tab1, tab2, tab3 = st.tabs(["점수 세부", "차트", "백테스트"])

    with tab1:
        st.markdown("**기술적 분석**")
        st.dataframe(pd.DataFrame(
            [(name, f"{last[f'T_{k}']:+.1f}", f"±{mx:g}") for k, name, mx in ss.TECH_PARTS[mode]],
            columns=["항목", "점수", "최대"]), hide_index=True, use_container_width=True)
        bb = "하단 아래(싼 구간)" if last["Close"] < last["BB_LOW"] else (
            "상단 위(과열 구간)" if last["Close"] > last["BB_UP"] else "밴드 안")
        vol = last["Volume"] / df["Volume"].tail(20).mean()
        st.caption(f"RSI {last['RSI']:.1f} · 볼린저밴드 {bb} · 60일 이탈도 {last['Z60']:+.1f} · "
                   f"거래량 20일 평균 대비 {vol:.1f}배")
        ma_txt = []
        for n in ss.LONG_MAS:
            ma = last[f"MA{n}"]
            ma_txt.append(f"{n}일선 데이터부족" if pd.isna(ma) else
                          f"{n}일선 {'위' if last['Close'] >= ma else '아래'}({(last['Close'] / ma - 1) * 100:+.1f}%)")
        st.caption(" · ".join(ma_txt))

        st.markdown("**매크로 (전일 종가 기준, 지표별 -1~+1)**")
        if info:
            st.dataframe(pd.DataFrame(
                [(label, val, f"{sc:+.1f}") for label, val, sc in info.values()],
                columns=["지표", "현재값", "점수"]), hide_index=True, use_container_width=True)
        else:
            st.caption("매크로 데이터를 가져오지 못했어요.")

        st.markdown("**뉴스·지정학**")
        if news:
            st.write(f"Claude 평가 {news['score']:+d} / ±10 — {news['summary']}")
            for r in news["risks"]:
                st.write(f"- {r}")
        elif heads:
            st.caption("Claude 분석 없음(API 키 미설정) → 0점. 최근 헤드라인:")
            for h in heads[:5]:
                st.write(f"· {h}")
        else:
            st.caption("뉴스 분석을 사용하지 않았거나 헤드라인을 가져오지 못했어요.")

    with tab2:
        fig = ss.make_figure(df, t)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with tab3:
        if use_bt:
            res = ss.compare_modes(df)
            ss.set_mode(mode)
            st.dataframe(pd.DataFrame(
                [(ss.MODE_NAME[m], r["전략 수익률"], r["매수 전환 횟수"]) for m, r in res.items()]
                + [("단순 보유", res[mode]["단순 보유 수익률"], "-")],
                columns=["방식", "수익률", "매수 횟수"]), hide_index=True, use_container_width=True)
            st.caption("기술+매크로 기준(뉴스 제외), 수수료·세금 미반영. 과거 성적이 미래를 보장하지 않아요.")
        else:
            st.caption("백테스트를 켜고 다시 분석해 보세요.")


# ---------------- 화면 ----------------
st.title("📈 주식 종합 신호")
st.caption("기술적 분석 + 매크로 + 뉴스·지정학 · 점수 -10~+10 · 참고용")

# API 키: Streamlit secrets 에 저장해 두면 자동 사용, 없으면 아래에 직접 입력
try:
    secret_key = st.secrets.get("ANTHROPIC_API_KEY", "")
except Exception:
    secret_key = ""
if secret_key:
    os.environ["ANTHROPIC_API_KEY"] = secret_key
else:
    with st.expander("뉴스 분석용 API 키 (선택)"):
        typed = st.text_input("Anthropic API 키", type="password")
        if typed:
            os.environ["ANTHROPIC_API_KEY"] = typed.strip()

with st.form("main"):
    chosen = st.multiselect("종목", list(PRESETS), default=list(PRESETS), format_func=lambda x: PRESETS[x])
    extra = st.text_input("다른 종목 추가 (한국은 종목코드, 미국은 티커 / 띄어쓰기로 구분)")
    mode = st.radio("분석 방식", ["reversion", "trend"], format_func=lambda m: ss.MODE_NAME[m], horizontal=True)
    col1, col2 = st.columns(2)
    use_news = col1.checkbox("뉴스·지정학 분석", value=True)
    use_bt = col2.checkbox("백테스트", value=True)
    submitted = st.form_submit_button("분석하기", use_container_width=True)

if submitted:
    tickers = chosen + [t.upper() for t in extra.split() if t.upper() not in chosen]
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if not tickers:
        st.warning("종목을 선택하거나 입력해 주세요.")
    if use_news and not has_key:
        st.info("API 키가 없어서 뉴스 점수는 0점으로 계산돼요. (나머지 분석은 정상)")
    for t in tickers:
        try:
            with st.spinner(f"{t} 분석 중..."):
                result = run_build(t, use_news, mode, has_key)
            render(t, *result, mode, use_bt)
        except Exception as e:
            st.error(f"{t}: {e}")
        st.divider()

st.caption("※ 참고용 도구입니다. 투자 판단과 책임은 본인에게 있습니다.")
