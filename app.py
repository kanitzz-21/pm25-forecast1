
import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import keras
import numpy as np
import pandas as pd
import streamlit as st

from data import COLS, fetch_dataset


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bangkok PM2.5 Forecast",
    page_icon="🌫️",
    layout="wide"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #f0f7ff 0%,
        #f8fbff 55%,
        #eaf6f7 100%
    );
}

/* Main container */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* Hero header */
.hero {
    background: linear-gradient(
        120deg,
        #102c54,
        #176b87,
        #159b9b
    );
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(16,44,84,0.15);
}

.hero h1 {
    color: white;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 10px;
}

.hero p {
    color: #d9f3f5;
    font-size: 15px;
    margin-bottom: 5px;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: white;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #e2edf5;
    box-shadow: 0 4px 14px rgba(30,70,110,0.06);
    transition: 0.2s;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 20px rgba(30,70,110,0.12);
}

div[data-testid="stMetricLabel"] {
    color: #64748b;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #123b63;
    font-weight: 800;
}

/* Tabs */
button[data-baseweb="tab"] {
    font-weight: 700;
    color: #527087;
    padding: 12px 20px;
}

button[data-baseweb="tab"][aria-selected="true"] {
    color: #087e8b;
}

/* Headings */
h1, h2, h3 {
    color: #153b5b;
    font-weight: 750;
}

h2 {
    border-left: 5px solid #159b9b;
    padding-left: 12px;
    margin-top: 25px;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 13px;
}

/* Dataframe */
div[data-testid="stDataFrame"] {
    background: white;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid #e2edf5;
}

/* Input */
div[data-baseweb="input"],
div[data-baseweb="select"] {
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #dce8ef;
}

/* Footer */
.footer {
    text-align: center;
    color: #8295a5;
    font-size: 13px;
    padding: 25px;
    margin-top: 35px;
}

/* Mobile */
@media (max-width: 768px) {
    .hero {
        padding: 23px;
    }

    .hero h1 {
        font-size: 25px;
    }

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🌫️ Bangkok Air Quality</h1>

    <p style="font-size:21px; font-weight:600;">
        ระบบพยากรณ์ค่าฝุ่น PM2.5 ล่วงหน้า 1 วัน
    </p>

    <p>
        AI & Sequential Learning Dashboard
    </p>

    <p>
        LSTM • GRU • Moving Average • Naive
    </p>

    <p>📍 กรุงเทพมหานคร ประเทศไทย</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD MODEL AND DATA
# ==========================================

with open("meta.json", encoding="utf-8") as f:
    meta = json.load(f)

model = st.cache_resource(keras.models.load_model)("model.keras")

today = datetime.now(ZoneInfo("Asia/Bangkok")).date()


@st.cache_data(ttl=3600)
def recent(day):
    return fetch_dataset(
        day - timedelta(days=45),
        day - timedelta(days=1),
        recent=True
    )


# ==========================================
# 5. PM2.5 LEVEL
# ==========================================

def level(v):
    if v <= 15:
        return "ดีมาก", "success"
    if v <= 25:
        return "ดี", "success"
    if v <= 37.5:
        return "ปานกลาง", "info"
    if v <= 75:
        return "เริ่มมีผลกระทบต่อสุขภาพ", "warning"

    return "มีผลกระทบต่อสุขภาพ", "error"


# ==========================================
# 6. FETCH RECENT DATA
# ==========================================

try:
    rec = recent(today).asfreq("D").ffill()

except Exception:
    st.error("ดึงข้อมูลไม่สำเร็จ โปรดลองใหม่ภายหลัง")
    st.stop()


w = meta["window"]
cols = meta["features"]

if len(rec) < w + 5:
    st.error("ข้อมูลย้อนหลังไม่พอสำหรับพยากรณ์")
    st.stop()


# ==========================================
# 7. LOAD HISTORICAL DATA
# ==========================================

hist = None

if os.path.exists("dataset_bangkok.csv"):

    hist = pd.read_csv(
        "dataset_bangkok.csv",
        index_col="date",
        parse_dates=True
    )[COLS].asfreq("D")

    df = pd.concat([
        hist[hist.index < rec.index[0]],
        rec
    ]).asfreq("D").ffill()

else:
    df = rec


# ==========================================
# 8. FORECAST FUNCTION
# ==========================================

@st.cache_data(ttl=3600)
def build(d):

    """พยากรณ์ทุกวันที่มีข้อมูลย้อนหลังครบ + วันถัดไป"""

    Z = np.stack([
        (d[c].to_numpy() - meta["mean"][c]) / meta["std"][c]
        for c in cols
    ], axis=1)

    X = np.stack([
        Z[p-w:p]
        for p in range(w, len(d)+1)
    ])

    P = np.maximum(
        model.predict(
            X,
            verbose=0,
            batch_size=256
        )[:, 0] * meta["std"]["pm25"]
        + meta["mean"]["pm25"],
        0
    )

    pm = d["pm25"].to_numpy()

    out = pd.DataFrame(
        {
            "ค่าจริง": list(pm[w:]) + [np.nan],
            "โมเดล": P,
            "Naive": pm[w-1:]
        },
        index=list(d.index[w:]) + [
            d.index[-1] + timedelta(days=1)
        ]
    )

    return out


bt = build(df)

target = bt.index[-1].date()

test = meta["metrics"][meta["best"]]["test"]

MODEL = f"โมเดล ({meta['best']})"


# ==========================================
# 9. DATA PERIOD
# ==========================================

def period(day):

    if hist is None:
        return None

    n = len(hist)

    d_val = hist.index[int(n * 0.70)]
    d_test = hist.index[int(n * 0.85)]

    if day < d_val:
        return (
            "warning",
            "ช่วงข้อมูลฝึก (train): โมเดลเคยเห็นช่วงนี้ตอนเทรน ผลจึงดูดีเกินจริง"
        )

    if day < d_test:
        return (
            "info",
            "ช่วง validation: ใช้เลือกโมเดลและปรับการหยุดเทรน"
        )

    if day <= hist.index[-1]:
        return (
            "success",
            "ช่วงทดสอบ (test): โมเดลไม่เคยเห็นตอนเทรน ใช้ประเมินผลได้"
        )

    return (
        "success",
        "ข้อมูลใหม่หลังเทรน: โมเดลไม่เคยเห็น"
    )


# ==========================================
# 10. NAVIGATION TABS
# ==========================================

tab1, tab2, tab3 = st.tabs([
    "📈 พยากรณ์",
    "🧪 ผลการทดลอง",
    "ℹ️ เกี่ยวกับโครงงาน"
])


# ==========================================
# TAB 1: FORECAST
# ==========================================

with tab1:

    st.subheader("📅 เลือกวันที่ต้องการพยากรณ์")

    sel_day = st.date_input(
        "เลือกวันที่ต้องการดู (ย้อนหลังได้)",
        value=target,
        min_value=bt.index[0].date(),
        max_value=target
    )

    sel = pd.Timestamp(sel_day)

    row = bt.loc[sel]

    pred = float(row["โมเดล"])
    naive_v = float(row["Naive"])
    actual = row["ค่าจริง"]

    has_actual = not np.isnan(actual)

    st.divider()

    st.subheader("📊 ภาพรวมคุณภาพอากาศ")

    # Metric cards
    a, b, c, d = st.columns(4)

    a.metric(
        f"AI Forecast ({sel:%d/%m/%Y})",
        f"{pred:.1f} µg/m³"
    )

    b.metric(
        "ค่าฝุ่นจริง",
        f"{actual:.1f} µg/m³" if has_actual else "ยังไม่มีข้อมูล"
    )

    c.metric(
        "Naive (ค่าเมื่อวาน)",
        f"{naive_v:.1f} µg/m³"
    )

    d.metric(
        "ความคลาดเคลื่อน",
        f"{abs(actual-pred):.1f} µg/m³"
        if has_actual
        else f"±{test['MAE']:.1f} µg/m³"
    )

    st.write("")

    name, kind = level(pred)

    getattr(st, kind)(
        f"ระดับที่โมเดลคาด: **{name}** "
        "(เกิน 37.5 µg/m³ ถือว่าเริ่มมีผลกระทบต่อสุขภาพ)"
    )

    tag = period(sel)

    if tag:
        getattr(st, tag[0])(tag[1])

    st.divider()

    # ======================================
    # ORIGINAL LINE CHART
    # ======================================

    st.subheader("📈 กราฟเปรียบเทียบค่าฝุ่น PM2.5")

    st.caption(
        "เปรียบเทียบค่าฝุ่นจริง ค่าที่โมเดลพยากรณ์ "
        "และค่า Naive ในแต่ละวัน"
    )

    max_days = (sel - bt.index[0]).days

    if max_days > 14:

        days = st.slider(
            "ช่วงกราฟย้อนหลังจากวันที่เลือก (วัน)",
            min_value=14,
            max_value=max_days,
            value=min(30, max_days)
        )

    else:
        days = max_days

    win = bt.loc[
        max(bt.index[0], sel - timedelta(days=days)):sel
    ].copy()

    win = win.rename(
        columns={
            "โมเดล": MODEL,
            "Naive": "Naive (ค่าเมื่อวาน)"
        }
    )

    win["เกณฑ์มาตรฐาน 37.5"] = 37.5

    # ใช้กราฟเดิม ไม่เปลี่ยนรูปแบบ
    st.line_chart(win, height=350)

    st.caption(
        "เส้นเกณฑ์ 37.5 µg/m³ ใช้เป็นระดับอ้างอิง "
        "สำหรับการเริ่มมีผลกระทบต่อสุขภาพ"
    )

    st.divider()

    # ======================================
    # ERROR METRICS
    # ======================================

    done = win.dropna(subset=["ค่าจริง"])

    if len(done) > 1:

        e_m = (done["ค่าจริง"] - done[MODEL]).abs()

        e_n = (
            done["ค่าจริง"] -
            done["Naive (ค่าเมื่อวาน)"]
        ).abs()

        st.subheader("📉 ผลการวัดความคลาดเคลื่อน")

        st.caption(
            "เปรียบเทียบความผิดพลาดของโมเดล "
            "และ Naive ยิ่งค่าต่ำยิ่งดี"
        )

        m1, m2, m3, m4 = st.columns(4)

        m1.metric("MAE โมเดล", f"{e_m.mean():.2f}")

        m2.metric("MAE Naive", f"{e_n.mean():.2f}")

        m3.metric(
            "RMSE โมเดล",
            f"{np.sqrt((e_m ** 2).mean()):.2f}"
        )

        m4.metric(
            "RMSE Naive",
            f"{np.sqrt((e_n ** 2).mean()):.2f}"
        )

        st.subheader("📊 กราฟความคลาดเคลื่อนรายวัน")

        st.caption(
            "แสดงความแตกต่างระหว่างค่าจริงกับค่าที่พยากรณ์ "
            "เพื่อเปรียบเทียบความแม่นยำ"
        )

        # ใช้กราฟเดิม
        st.line_chart(
            pd.DataFrame({
                "โมเดล": e_m,
                "Naive": e_n
            }),
            height=280
        )

        st.info(
            f"โมเดลแม่นกว่า Naive ใน "
            f"{(e_m < e_n).mean() * 100:.0f}% "
            f"ของวันที่แสดง | {len(done)} วัน "
            "ตัวเลขนี้ขึ้นกับช่วงที่เลือก "
            "ผลประเมินหลักอยู่ในแท็บผลการทดลอง"
        )

    st.divider()

    # ======================================
    # INPUT DATA TABLE
    # ======================================

    st.subheader("📋 ข้อมูลย้อนหลังที่ใช้ในการพยากรณ์")

    st.caption(
        "แสดงข้อมูล 7 วันก่อนวันที่เลือก "
        "ซึ่งเป็นส่วนหนึ่งของข้อมูลที่ใช้ประกอบการพยากรณ์"
    )

    wt = df.loc[
        :sel - timedelta(days=1)
    ].tail(7).rename(
        columns={
            "pm25": "PM2.5 (µg/m³)",
            "temp": "อุณหภูมิ (°C)",
            "humidity": "ความชื้น (%)",
            "precip": "ฝน (mm)",
            "wind": "ลม (km/h)"
        }
    )

    wt["ฝน (mm)"] = np.expm1(wt["ฝน (mm)"])

    wt.index = wt.index.strftime("%d/%m/%Y")

    st.dataframe(
        wt.round(1),
        use_container_width=True
    )


# ==========================================
# TAB 2: EXPERIMENT RESULTS
# ==========================================

with tab2:

    st.subheader("🧪 ผลการทดลองและเปรียบเทียบโมเดล")

    st.caption(
        "เปรียบเทียบประสิทธิภาพของแต่ละวิธี "
        "โดยใช้ค่าความคลาดเคลื่อน MAE และ RMSE"
    )

    rows = [
        {
            "วิธี": k,
            "MAE (validation)": v["val"]["MAE"],
            "RMSE (validation)": v["val"]["RMSE"],
            "MAE (ทดสอบ)": v["test"]["MAE"],
            "RMSE (ทดสอบ)": v["test"]["RMSE"]
        }
        for k, v in meta["metrics"].items()
    ]

    res = pd.DataFrame(rows).set_index("วิธี")

    st.divider()

    st.subheader("📋 ตารางเปรียบเทียบผลการทดลอง")

    st.caption(
        "แสดงค่าความคลาดเคลื่อนของทุกวิธี "
        "ทั้งชุด Validation และชุดทดสอบ"
    )

    st.dataframe(
        res.round(2),
        use_container_width=True
    )

    st.divider()

    st.subheader("📊 กราฟเปรียบเทียบประสิทธิภาพแต่ละโมเดล")

    st.caption(
        "เปรียบเทียบค่า MAE และ RMSE บนชุดทดสอบ "
        "ค่าที่ต่ำกว่าแสดงถึงความคลาดเคลื่อนที่น้อยกว่า"
    )

    # ใช้กราฟแท่งเดิม
    st.bar_chart(
        res[["MAE (ทดสอบ)", "RMSE (ทดสอบ)"]],
        height=350
    )

    st.divider()

    naive = meta["metrics"]["Naive"]["test"]

    mine = test

    st.info(
        f"โมเดลที่เลือกจากชุด validation คือ **{meta['best']}** "
        f"| บนชุดทดสอบ: "
        f"MAE {mine['MAE']:.2f} "
        f"(Naive {naive['MAE']:.2f}), "
        f"RMSE {mine['RMSE']:.2f} "
        f"(Naive {naive['RMSE']:.2f}). "
        "RMSE ให้น้ำหนักกับความผิดพลาดครั้งใหญ่มากกว่า MAE"
    )

    if os.path.exists("test_forecast.png"):

        st.subheader("📈 ค่าจริงกับค่าพยากรณ์บนชุดทดสอบ")

        st.caption(
            "ภาพแสดงผลการพยากรณ์เทียบกับข้อมูลจริง "
            "ในช่วงทดสอบของโมเดล"
        )

        st.image(
            "test_forecast.png",
            use_container_width=True
        )


# ==========================================
# TAB 3: ABOUT PROJECT
# ==========================================

with tab3:

    st.subheader("ℹ️ เกี่ยวกับโครงงาน")

    st.markdown("""
    ### 🎯 ปัญหาและความสำคัญ

    ฝุ่น PM2.5 ส่งผลกระทบต่อสุขภาพของประชาชน
    การพยากรณ์ค่าฝุ่นล่วงหน้าช่วยให้สามารถวางแผน
    การทำกิจกรรมกลางแจ้งได้อย่างเหมาะสม

    ---

    ### 📂 แหล่งข้อมูล

    PM2.5 และสภาพอากาศ ได้แก่ อุณหภูมิ ความชื้น
    ปริมาณฝน และความเร็วลม รายชั่วโมงของกรุงเทพฯ
    จาก Open-Meteo และนำมาเฉลี่ยเป็นรายวัน

    ตั้งแต่วันที่ 5 สิงหาคม 2565

    **หมายเหตุ:** PM2.5 เป็นค่าประมาณจากแบบจำลอง CAMS
    ไม่ใช่ค่าจากสถานีตรวจวัดจริง

    ---

    ### ⚙️ วิธีการทำงาน

    - ใช้ข้อมูลย้อนหลังตามจำนวนวันที่กำหนด
      เพื่อทำนายค่าเฉลี่ย PM2.5 ของวันถัดไป
    - แบ่งข้อมูลตามลำดับเวลา 70% / 15% / 15%
      (Train / Validation / Test)
    - ปรับสเกลด้วยสถิติจากชุด Train เท่านั้น
      เพื่อป้องกัน Data Leakage
    - ใช้ Naive และ Moving Average 7 วัน
      เป็นวิธีพื้นฐานสำหรับเปรียบเทียบ
    - ใช้โมเดล LSTM และ GRU
      เปรียบเทียบทั้งข้อมูล PM2.5 อย่างเดียว
      และข้อมูลที่เพิ่มสภาพอากาศ
    - เลือกโมเดลที่เหมาะสมจากชุด Validation

    ---

    ### ⚠️ ข้อจำกัดของโครงงาน

    - ฝึกโมเดลเพียงครั้งเดียว (Seed เดียว)
      ผลลัพธ์อาจมีความผันผวน
    - ชุดข้อมูลทดสอบมีจำนวนวันจำกัด
    - ไม่ได้นำข้อมูลแหล่งกำเนิดฝุ่น
      เช่น จุดความร้อนหรือการจราจรมาใช้
    - ข้อมูลสภาพอากาศช่วงล่าสุดมาจาก API
      คนละตัวกับช่วงที่ใช้ฝึกโมเดล
      จึงอาจมีความแตกต่างเล็กน้อย

    ---

    ### 🛡️ Responsible AI

    ค่าที่แสดงเป็นเพียงการประมาณจากแบบจำลอง
    ไม่ควรใช้แทนประกาศอย่างเป็นทางการ
    ของกรมควบคุมมลพิษ

    โมเดลอาจพลาดเหตุการณ์ที่ค่าฝุ่นเพิ่มสูงขึ้น
    อย่างกะทันหันได้
    """)


# ==========================================
# 11. FOOTER
# ==========================================

st.markdown("""
<hr>

<div class="footer">
    🌫️ Bangkok PM2.5 Forecast Dashboard

    <br>

    Sequential Learning Project

    <br>

    Educational Purpose Only © 2026
</div>
""", unsafe_allow_html=True)
