import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import keras
import numpy as np
import pandas as pd
import streamlit as st
from data import COLS, fetch_dataset

st.set_page_config(page_title="Bangkok Weather & PM2.5", page_icon="🌤️", layout="wide")
st.markdown("""<style>
.stApp{background:radial-gradient(circle at 10% 10%,rgba(255,255,255,.85),transparent 35%),linear-gradient(135deg,#b9e7ff,#d9f2ff 45%,#a6d9f5);background-attachment:fixed}
.block-container{padding-top:2rem;padding-bottom:2rem;max-width:1450px}
.hero{background:linear-gradient(120deg,#2476ad,#299bc2,#48b6c9);padding:30px;border-radius:24px;color:#e8f8ff;margin-bottom:28px;box-shadow:0 10px 30px rgba(36,118,173,.22)}
.hero h1{color:#fff!important;font-size:34px;font-weight:800;margin:0 0 12px}
.hero p{margin:6px 0}
div[data-testid=stMetric]{background:rgba(255,255,255,.96);padding:20px;border-radius:18px;border:1px solid #d6edfa;box-shadow:0 5px 18px rgba(45,120,170,.1)}
div[data-testid=stMetricLabel]{color:#64849b;font-weight:600}
div[data-testid=stMetricValue]{color:#15517c;font-weight:800}
h1,h2,h3{color:#174d70;font-weight:750}
button[data-baseweb=tab]{font-weight:700;color:#47758f}
div[data-testid=stAlert],div[data-testid=stDataFrame]{border-radius:14px}
.footer{text-align:center;color:#557d96;font-size:13px;padding:25px}
</style>""", unsafe_allow_html=True)
st.markdown("""<div class="hero"><h1>🌤️ Bangkok Weather</h1>
<p style="font-size:22px;font-weight:700">ระบบพยากรณ์ค่าฝุ่น PM2.5 ล่วงหน้า 1 วัน</p>
<p>AI & Sequential Learning Dashboard</p><p>LSTM • GRU • Moving Average • Naive</p>
<p>📍 กรุงเทพมหานคร ประเทศไทย</p></div>""", unsafe_allow_html=True)

meta = json.load(open("meta.json", encoding="utf-8"))
model = st.cache_resource(keras.models.load_model)("model.keras")
today = datetime.now(ZoneInfo("Asia/Bangkok")).date()
w, cols, MODEL = meta["window"], meta["features"], f"โมเดล ({meta['best']})"
test, naive_test = meta["metrics"][meta["best"]]["test"], meta["metrics"]["Naive"]["test"]


@st.cache_data(ttl=3600)
def recent(day):
    return fetch_dataset(day - timedelta(days=45), day - timedelta(days=1), recent=True)


def level(v):  # เกณฑ์ PM2.5 เฉลี่ย 24 ชม. (ตรวจกับประกาศฉบับล่าสุดของกรมควบคุมมลพิษ)
    levels = [(15, "ดีมาก", "success"), (25, "ดี", "success"), (37.5, "ปานกลาง", "info"),
              (75, "เริ่มมีผลกระทบต่อสุขภาพ", "warning"), (1e9, "มีผลกระทบต่อสุขภาพ", "error")]
    return next(x[1:] for x in levels if v <= x[0])


def head(title, caption):
    st.subheader(title)
    st.caption(caption)


try:
    rec = recent(today).asfreq("D").ffill()
except Exception:
    st.error("ดึงข้อมูลไม่สำเร็จ โปรดลองใหม่ภายหลัง")
    st.stop()
if len(rec) < w + 5:
    st.error("ข้อมูลย้อนหลังไม่พอสำหรับพยากรณ์")
    st.stop()

hist = None  # ข้อมูลที่ใช้เทรน รวมกับข้อมูลล่าสุด เพื่อเลือกดูวันก่อนหน้าได้
df = rec
if os.path.exists("dataset_bangkok.csv"):
    hist = pd.read_csv("dataset_bangkok.csv", index_col="date", parse_dates=True)[COLS].asfreq("D")
    df = pd.concat([hist[hist.index < rec.index[0]], rec]).asfreq("D").ffill()


@st.cache_data(ttl=3600)
def build(d):
    """พยากรณ์ทุกวันที่มีข้อมูลย้อนหลังครบ + วันถัดไป"""
    Z = np.stack([(d[c].to_numpy() - meta["mean"][c]) / meta["std"][c] for c in cols], axis=1)
    X = np.stack([Z[p - w:p] for p in range(w, len(d) + 1)])
    P = np.maximum(model.predict(X, verbose=0, batch_size=256)[:, 0] * meta["std"]["pm25"] + meta["mean"]["pm25"], 0)
    pm = d["pm25"].to_numpy()
    return pd.DataFrame({"ค่าจริง": list(pm[w:]) + [np.nan], "โมเดล": P, "Naive": pm[w - 1:]},
                        index=list(d.index[w:]) + [d.index[-1] + timedelta(days=1)])


def period(day):
    if hist is None:
        return None
    n = len(hist)
    if day < hist.index[int(n * .70)]:
        return "warning", "ช่วงข้อมูลฝึก (train): โมเดลเคยเห็นช่วงนี้ตอนเทรน ผลจึงดูดีเกินจริง"
    if day < hist.index[int(n * .85)]:
        return "info", "ช่วง validation: ใช้เลือกโมเดลและปรับการหยุดเทรน"
    if day <= hist.index[-1]:
        return "success", "ช่วงทดสอบ (test): โมเดลไม่เคยเห็นตอนเทรน ใช้ประเมินผลได้"
    return "success", "ข้อมูลใหม่หลังเทรน: โมเดลไม่เคยเห็น"


bt = build(df)
target = bt.index[-1].date()
tab1, tab2, tab3 = st.tabs(["🌤️ พยากรณ์", "📊 ผลการทดลอง", "ℹ️ เกี่ยวกับโครงงาน"])

with tab1:
    st.subheader("📅 เลือกวันที่ต้องการพยากรณ์")
    sel = pd.Timestamp(st.date_input("เลือกวันที่ต้องการดู (ย้อนหลังได้)", value=target,
                                     min_value=bt.index[0].date(), max_value=target))
    pred, naive_v, actual = (float(bt.loc[sel, k]) for k in ("โมเดล", "Naive", "ค่าจริง"))
    has_actual = not np.isnan(actual)
    st.divider()
    st.subheader("🌥️ ภาพรวมคุณภาพอากาศ")
    cards = [(f"AI Forecast ({sel:%d/%m/%Y})", f"{pred:.1f} µg/m³"),
             ("ค่าฝุ่นจริง", f"{actual:.1f} µg/m³" if has_actual else "ยังไม่มีข้อมูล"),
             ("Naive (ค่าเมื่อวาน)", f"{naive_v:.1f} µg/m³"),
             ("ความคลาดเคลื่อน", f"{abs(actual - pred):.1f} µg/m³" if has_actual else f"±{test['MAE']:.1f} µg/m³")]
    for c, (label, value) in zip(st.columns(4), cards):
        c.metric(label, value)
    name, kind = level(pred)
    getattr(st, kind)(f"🌫️ ระดับที่โมเดลคาด: **{name}** (เกิน 37.5 µg/m³ ถือว่าเริ่มมีผลกระทบต่อสุขภาพ)")
    if period(sel):
        getattr(st, period(sel)[0])(period(sel)[1])
    st.divider()

    head("📈 กราฟเปรียบเทียบค่าฝุ่น PM2.5", "เปรียบเทียบค่าฝุ่นจริง ค่าที่โมเดลพยากรณ์ และค่า Naive ในแต่ละวัน")
    max_days = (sel - bt.index[0]).days
    days = st.slider("ช่วงกราฟย้อนหลังจากวันที่เลือก (วัน)", 14, max_days, min(30, max_days)) if max_days > 14 else max_days
    win = bt.loc[max(bt.index[0], sel - timedelta(days=days)):sel].rename(
        columns={"โมเดล": MODEL, "Naive": "Naive (ค่าเมื่อวาน)"})
    win["เกณฑ์มาตรฐาน 37.5"] = 37.5
    st.line_chart(win, height=350)
    st.caption("เส้นเกณฑ์ 37.5 µg/m³ ใช้เป็นระดับอ้างอิงสำหรับการเริ่มมีผลกระทบต่อสุขภาพ")
    st.divider()

    done = win.dropna(subset=["ค่าจริง"])
    if len(done) > 1:
        e_m, e_n = [(done["ค่าจริง"] - done[c]).abs() for c in (MODEL, "Naive (ค่าเมื่อวาน)")]
        head("📉 ผลการวัดความคลาดเคลื่อน", "เปรียบเทียบความผิดพลาดของโมเดลและ Naive ยิ่งค่าต่ำยิ่งดี")
        stats = [("MAE โมเดล", e_m.mean()), ("MAE Naive", e_n.mean()),
                 ("RMSE โมเดล", np.sqrt((e_m ** 2).mean())), ("RMSE Naive", np.sqrt((e_n ** 2).mean()))]
        for c, (label, value) in zip(st.columns(4), stats):
            c.metric(label, f"{value:.2f}")
        head("📊 กราฟความคลาดเคลื่อนรายวัน", "แสดงความแตกต่างระหว่างค่าจริงกับค่าที่พยากรณ์")
        st.line_chart(pd.DataFrame({"โมเดล": e_m, "Naive": e_n}), height=280)
        st.info(f"โมเดลแม่นกว่า Naive ใน {(e_m < e_n).mean() * 100:.0f}% ของวันที่แสดง | {len(done)} วัน "
                "ตัวเลขนี้ขึ้นกับช่วงที่เลือก ผลประเมินหลักอยู่ในแท็บผลการทดลอง")
    st.divider()

    head("📋 ข้อมูลย้อนหลังที่ใช้ในการพยากรณ์", "แสดงข้อมูล 7 วันก่อนวันที่เลือก ซึ่งเป็นข้อมูลที่ใช้ประกอบการพยากรณ์")
    wt = df.loc[:sel - timedelta(days=1)].tail(7).rename(columns={
        "pm25": "PM2.5 (µg/m³)", "temp": "อุณหภูมิ (°C)", "humidity": "ความชื้น (%)",
        "precip": "ฝน (mm)", "wind": "ลม (km/h)"})
    wt["ฝน (mm)"] = np.expm1(wt["ฝน (mm)"])
    wt.index = wt.index.strftime("%d/%m/%Y")
    st.dataframe(wt.round(1))

with tab2:
    head("🧪 ผลการทดลองและเปรียบเทียบโมเดล", "เปรียบเทียบประสิทธิภาพของแต่ละวิธี โดยใช้ค่า MAE และ RMSE")
    res = pd.DataFrame([{"วิธี": k, "MAE (validation)": v["val"]["MAE"], "RMSE (validation)": v["val"]["RMSE"],
                         "MAE (ทดสอบ)": v["test"]["MAE"], "RMSE (ทดสอบ)": v["test"]["RMSE"]}
                        for k, v in meta["metrics"].items()]).set_index("วิธี")
    st.divider()
    head("📋 ตารางเปรียบเทียบผลการทดลอง", "แสดงค่าความคลาดเคลื่อนของทุกวิธี ทั้งชุด Validation และชุดทดสอบ")
    st.dataframe(res.round(2))
    st.divider()
    head("📊 กราฟเปรียบเทียบประสิทธิภาพแต่ละโมเดล",
         "เปรียบเทียบค่า MAE และ RMSE บนชุดทดสอบ ค่าที่ต่ำกว่าแสดงถึงความคลาดเคลื่อนที่น้อยกว่า")
    st.bar_chart(res[["MAE (ทดสอบ)", "RMSE (ทดสอบ)"]], height=350)
    st.info(f"โมเดลที่เลือกจากชุด validation คือ **{meta['best']}** | บนชุดทดสอบ: "
            f"MAE {test['MAE']:.2f} (Naive {naive_test['MAE']:.2f}), RMSE {test['RMSE']:.2f} "
            f"(Naive {naive_test['RMSE']:.2f}). RMSE ให้น้ำหนักกับความผิดพลาดครั้งใหญ่มากกว่า MAE")
    if os.path.exists("test_forecast.png"):
        head("📈 ค่าจริงกับค่าพยากรณ์บนชุดทดสอบ", "ภาพแสดงผลการพยากรณ์เทียบกับข้อมูลจริงในช่วงทดสอบของโมเดล")
        st.image("test_forecast.png")

with tab3:
    st.subheader("ℹ️ เกี่ยวกับโครงงาน")
    st.markdown("""
### 🌫️ ปัญหาและความสำคัญ
ฝุ่น PM2.5 ส่งผลกระทบต่อสุขภาพ การพยากรณ์ค่าฝุ่นล่วงหน้าช่วยวางแผนทำกิจกรรมกลางแจ้งได้อย่างเหมาะสม

### 🌦️ แหล่งข้อมูล
PM2.5 และสภาพอากาศ (อุณหภูมิ ความชื้น ปริมาณฝน ความเร็วลม) รายชั่วโมงของกรุงเทพฯ จาก Open-Meteo
เฉลี่ยเป็นรายวัน ตั้งแต่ 5 สิงหาคม 2565 **หมายเหตุ:** PM2.5 เป็นค่าประมาณจากแบบจำลอง CAMS ไม่ใช่ค่าจากสถานีตรวจวัดจริง

### ⚙️ วิธีการทำงาน
- ใช้ข้อมูลย้อนหลังตามจำนวนวันที่กำหนด เพื่อทำนายค่าเฉลี่ย PM2.5 ของวันถัดไป
- แบ่งข้อมูลตามลำดับเวลา 70% / 15% / 15% (Train / Validation / Test)
- ปรับสเกลด้วยสถิติจากชุด Train เท่านั้น เพื่อป้องกัน Data Leakage
- ใช้ Naive และ Moving Average 7 วัน เป็นวิธีพื้นฐานสำหรับเปรียบเทียบ
- ใช้ LSTM และ GRU เปรียบเทียบทั้งข้อมูล PM2.5 อย่างเดียว และข้อมูลที่เพิ่มสภาพอากาศ
- เลือกโมเดลที่เหมาะสมจากชุด Validation

### ⚠️ ข้อจำกัดของโครงงาน
- ฝึกโมเดลเพียงครั้งเดียว (Seed เดียว) ผลลัพธ์อาจมีความผันผวน
- ชุดข้อมูลทดสอบมีจำนวนวันจำกัด
- ไม่ได้ใช้ข้อมูลแหล่งกำเนิดฝุ่น เช่น จุดความร้อนหรือการจราจร
- ข้อมูลสภาพอากาศช่วงล่าสุดมาจาก API คนละตัวกับช่วงที่ใช้เทรน จึงอาจมีความแตกต่างเล็กน้อย

### 🛡️ Responsible AI
ค่าที่แสดงเป็นเพียงการประมาณจากแบบจำลอง ไม่ควรใช้แทนประกาศอย่างเป็นทางการของกรมควบคุมมลพิษ
และโมเดลอาจพลาดเหตุการณ์ที่ค่าฝุ่นเพิ่มสูงขึ้นอย่างกะทันหันได้
""")

st.markdown('<hr><div class="footer">🌤️ Bangkok Weather & PM2.5 Forecast<br>'
            'AI & Sequential Learning Project<br>Educational Purpose Only © 2026</div>', unsafe_allow_html=True)
