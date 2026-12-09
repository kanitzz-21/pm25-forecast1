import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import keras
import numpy as np
import pandas as pd
import streamlit as st
from data import COLS, fetch_dataset

st.set_page_config(page_title="PM2.5 Forecast", page_icon="🌫️", layout="wide")
st.title("🌫️ พยากรณ์ PM2.5 กรุงเทพฯ ล่วงหน้า 1 วัน")
st.caption("โครงงาน Sequential Learning: เทียบ Naive, Moving Average, LSTM และ GRU "
           "(ใช้เพื่อการศึกษา ไม่ใช่ประกาศทางการ)")

meta = json.load(open("meta.json"))
model = st.cache_resource(keras.models.load_model)("model.keras")
today = datetime.now(ZoneInfo("Asia/Bangkok")).date()


@st.cache_data(ttl=3600)
def recent(day):
    return fetch_dataset(day - timedelta(days=45), day - timedelta(days=1), recent=True)


def level(v):  # เกณฑ์ PM2.5 เฉลี่ย 24 ชม. ของกรมควบคุมมลพิษ (โปรดตรวจกับประกาศฉบับล่าสุด)
    if v <= 15: return "ดีมาก", "success"
    if v <= 25: return "ดี", "success"
    if v <= 37.5: return "ปานกลาง", "info"
    if v <= 75: return "เริ่มมีผลกระทบต่อสุขภาพ", "warning"
    return "มีผลกระทบต่อสุขภาพ", "error"


try:
    rec = recent(today).asfreq("D").ffill()
except Exception:
    st.error("ดึงข้อมูลไม่สำเร็จ โปรดลองใหม่ภายหลัง")
    st.stop()
w, cols = meta["window"], meta["features"]
if len(rec) < w + 5:
    st.error("ข้อมูลย้อนหลังไม่พอสำหรับพยากรณ์")
    st.stop()

# ข้อมูลย้อนหลังทั้งหมด (ใช้ตอนเทรน) รวมกับข้อมูลล่าสุด เพื่อให้เลือกดูวันก่อนหน้าได้
hist = None
if os.path.exists("dataset_bangkok.csv"):
    hist = pd.read_csv("dataset_bangkok.csv", index_col="date", parse_dates=True)[COLS].asfreq("D")
    df = pd.concat([hist[hist.index < rec.index[0]], rec]).asfreq("D").ffill()
else:
    df = rec


@st.cache_data(ttl=3600)
def build(d):
    """พยากรณ์ทุกวันที่มีข้อมูลย้อนหลังครบ + วันถัดไป"""
    Z = np.stack([(d[c].to_numpy() - meta["mean"][c]) / meta["std"][c] for c in cols], axis=1)
    X = np.stack([Z[p - w:p] for p in range(w, len(d) + 1)])
    P = np.maximum(model.predict(X, verbose=0, batch_size=256)[:, 0] * meta["std"]["pm25"]
                   + meta["mean"]["pm25"], 0)
    pm = d["pm25"].to_numpy()
    out = pd.DataFrame({"ค่าจริง": list(pm[w:]) + [np.nan], "โมเดล": P, "Naive": pm[w - 1:]},
                       index=list(d.index[w:]) + [d.index[-1] + timedelta(days=1)])
    return out


bt = build(df)
target = bt.index[-1].date()
test = meta["metrics"][meta["best"]]["test"]
MODEL = f"โมเดล ({meta['best']})"


def period(day):
    """วันที่เลือกอยู่ในช่วงข้อมูลส่วนไหนของการเทรน"""
    if hist is None:
        return None
    n = len(hist)
    d_val, d_test = hist.index[int(n * 0.70)], hist.index[int(n * 0.85)]
    if day < d_val:
        return "warning", "ช่วงข้อมูลฝึก (train): โมเดลเคยเห็นช่วงนี้ตอนเทรน ผลจึงดูดีเกินจริง"
    if day < d_test:
        return "info", "ช่วง validation: ใช้เลือกโมเดลและปรับการหยุดเทรน"
    if day <= hist.index[-1]:
        return "success", "ช่วงทดสอบ (test): โมเดลไม่เคยเห็นตอนเทรน ใช้ประเมินผลได้"
    return "success", "ข้อมูลใหม่หลังเทรน: โมเดลไม่เคยเห็น"


tab1, tab2, tab3 = st.tabs(["📈 พยากรณ์", "🧪 ผลการทดลอง", "ℹ️ เกี่ยวกับโครงงาน"])

with tab1:
    sel_day = st.date_input("เลือกวันที่ต้องการดู (ย้อนหลังได้)", value=target,
                            min_value=bt.index[0].date(), max_value=target)
    sel = pd.Timestamp(sel_day)
    row = bt.loc[sel]
    pred, naive_v, actual = float(row["โมเดล"]), float(row["Naive"]), row["ค่าจริง"]
    has_actual = not np.isnan(actual)

    a, b, c, d = st.columns(4)
    a.metric(f"โมเดลทำนาย {sel:%d/%m/%Y}", f"{pred:.1f} µg/m³")
    b.metric("ค่าจริง", f"{actual:.1f} µg/m³" if has_actual else "ยังไม่มีข้อมูล")
    c.metric("Naive (ค่าเมื่อวาน)", f"{naive_v:.1f} µg/m³")
    d.metric("ความคลาดเคลื่อนของโมเดล",
             f"{abs(actual - pred):.1f} µg/m³" if has_actual else f"±{test['MAE']:.1f} (เฉลี่ยชุดทดสอบ)")
    name, kind = level(pred)
    getattr(st, kind)(f"ระดับที่โมเดลคาด: **{name}** (เกิน 37.5 µg/m³ ถือว่าเริ่มมีผลกระทบต่อสุขภาพ)")
    tag = period(sel)
    if tag:
        getattr(st, tag[0])(tag[1])

    max_days = (sel - bt.index[0]).days
    if max_days > 14:
        days = st.slider("ช่วงกราฟย้อนหลังจากวันที่เลือก (วัน)", min_value=14, max_value=max_days,
                         value=min(30, max_days))
    else:
        days = max_days
    win = bt.loc[max(bt.index[0], sel - timedelta(days=days)):sel].copy()
    win = win.rename(columns={"โมเดล": MODEL, "Naive": "Naive (ค่าเมื่อวาน)"})
    win["เกณฑ์มาตรฐาน 37.5"] = 37.5
    st.subheader("กราฟเปรียบเทียบ: ค่าจริง vs โมเดล vs Naive")
    st.line_chart(win, height=340)

    done = win.dropna(subset=["ค่าจริง"])
    if len(done) > 1:
        e_m = (done["ค่าจริง"] - done[MODEL]).abs()
        e_n = (done["ค่าจริง"] - done["Naive (ค่าเมื่อวาน)"]).abs()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE โมเดล", f"{e_m.mean():.2f}")
        m2.metric("MAE Naive", f"{e_n.mean():.2f}")
        m3.metric("RMSE โมเดล", f"{np.sqrt((e_m ** 2).mean()):.2f}")
        m4.metric("RMSE Naive", f"{np.sqrt((e_n ** 2).mean()):.2f}")
        st.subheader("ความคลาดเคลื่อนรายวัน (ยิ่งต่ำยิ่งดี)")
        st.line_chart(pd.DataFrame({"โมเดล": e_m, "Naive": e_n}), height=240)
        st.caption(f"โมเดลแม่นกว่า Naive ใน {(e_m < e_n).mean() * 100:.0f}% ของวันที่แสดง "
                   f"| {len(done)} วัน ตัวเลขนี้ขึ้นกับช่วงที่เลือก ผลประเมินหลักอยู่ในแท็บผลการทดลอง")

    st.subheader("ข้อมูลที่โมเดลใช้ทำนายวันที่เลือก (7 วันก่อนหน้า)")
    wt = df.loc[:sel - timedelta(days=1)].tail(7).rename(
        columns={"pm25": "PM2.5 (µg/m³)", "temp": "อุณหภูมิ (°C)", "humidity": "ความชื้น (%)",
                 "precip": "ฝน (mm)", "wind": "ลม (km/h)"})
    wt["ฝน (mm)"] = np.expm1(wt["ฝน (mm)"])
    wt.index = wt.index.strftime("%d/%m/%Y")
    st.dataframe(wt.round(1))

with tab2:
    rows = [{"วิธี": k, "MAE (validation)": v["val"]["MAE"], "RMSE (validation)": v["val"]["RMSE"],
             "MAE (ทดสอบ)": v["test"]["MAE"], "RMSE (ทดสอบ)": v["test"]["RMSE"]}
            for k, v in meta["metrics"].items()]
    res = pd.DataFrame(rows).set_index("วิธี")
    st.subheader("เปรียบเทียบทุกวิธี (ยิ่งต่ำยิ่งดี)")
    st.dataframe(res.round(2))
    st.bar_chart(res[["MAE (ทดสอบ)", "RMSE (ทดสอบ)"]], height=300)
    naive, mine = meta["metrics"]["Naive"]["test"], test
    st.info(f"โมเดลที่เลือกจากชุด validation คือ **{meta['best']}** | บนชุดทดสอบ: "
            f"MAE {mine['MAE']:.2f} (Naive {naive['MAE']:.2f}), RMSE {mine['RMSE']:.2f} (Naive {naive['RMSE']:.2f}). "
            "RMSE ให้น้ำหนักกับความผิดพลาดครั้งใหญ่มากกว่า MAE")
    if os.path.exists("test_forecast.png"):
        st.subheader("ค่าจริงกับค่าพยากรณ์บนชุดทดสอบ")
        st.image("test_forecast.png")

with tab3:
    st.markdown(f"""
**ปัญหา:** ฝุ่น PM2.5 กระทบสุขภาพ การรู้ค่าล่วงหน้าช่วยวางแผนกิจกรรมกลางแจ้งได้

**ข้อมูล:** PM2.5 และสภาพอากาศ (อุณหภูมิ ความชื้น ฝน ลม) รายชั่วโมงของกรุงเทพฯ จาก Open-Meteo เฉลี่ยเป็นรายวัน
ตั้งแต่ 5 ส.ค. 2565 PM2.5 เป็น **ค่าประมาณจากแบบจำลอง CAMS ไม่ใช่ค่าจากสถานีตรวจวัดจริง**

**วิธีการ**
- ใช้ข้อมูลย้อนหลัง {w} วัน ทำนายค่าเฉลี่ยของวันถัดไป
- แบ่งข้อมูลตามลำดับเวลา 70% / 15% / 15% (train / validation / test) และปรับสเกลด้วยสถิติจากชุด train เท่านั้น เพื่อกัน data leakage
- Baseline: Naive (ใช้ค่าเมื่อวาน) และ Moving Average 7 วัน
- โมเดล: LSTM และ GRU เทียบแบบใช้ PM2.5 อย่างเดียวกับแบบเพิ่มสภาพอากาศ เลือกโมเดลจากชุด validation

**ข้อจำกัด**
- เทรนครั้งเดียว (seed เดียว) และชุดทดสอบมีจำนวนวันจำกัด ความต่างเล็ก ๆ ระหว่างโมเดลอาจเป็นความผันผวน
- ไม่ได้ใช้ข้อมูลแหล่งกำเนิดฝุ่น เช่น จุดความร้อนหรือการจราจร
- ข้อมูลสภาพอากาศช่วงล่าสุดมาจาก API คนละตัวกับช่วงที่ใช้เทรน อาจต่างกันเล็กน้อย

**Responsible AI:** ค่าที่แสดงเป็นเพียงการประมาณ ไม่ควรใช้ตัดสินใจด้านสุขภาพแทนประกาศของกรมควบคุมมลพิษ
และโมเดลอาจพลาดเหตุการณ์ฝุ่นพุ่งกะทันหัน
""")
