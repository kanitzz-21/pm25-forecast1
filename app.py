import json
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import keras
import numpy as np
import pandas as pd
import streamlit as st
from data import fetch_dataset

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
    df = recent(today).asfreq("D").ffill()
except Exception:
    st.error("ดึงข้อมูลไม่สำเร็จ โปรดลองใหม่ภายหลัง")
    st.stop()
w, cols = meta["window"], meta["features"]
if len(df) < w + 5:
    st.error("ข้อมูลย้อนหลังไม่พอสำหรับพยากรณ์")
    st.stop()

# พยากรณ์ทุกวันที่มีข้อมูลย้อนหลังครบ + วันถัดไป
Z = np.stack([(df[c].to_numpy() - meta["mean"][c]) / meta["std"][c] for c in cols], axis=1)
pos = np.arange(w, len(df) + 1)
X = np.stack([Z[p - w:p] for p in pos])
P = np.maximum(model.predict(X, verbose=0)[:, 0] * meta["std"]["pm25"] + meta["mean"]["pm25"], 0)
pm = df["pm25"].to_numpy()
bt = pd.DataFrame({"ค่าจริง": list(pm[w:]) + [np.nan],
                   f"โมเดล ({meta['best']})": P,
                   "Naive (ค่าเมื่อวาน)": pm[w - 1:]},
                  index=list(df.index[w:]) + [df.index[-1] + timedelta(days=1)])
bt["เกณฑ์มาตรฐาน 37.5"] = 37.5
pred, last = float(P[-1]), float(pm[-1])
target = bt.index[-1].date()
test = meta["metrics"][meta["best"]]["test"]

tab1, tab2, tab3 = st.tabs(["📈 พยากรณ์", "🧪 ผลการทดลอง", "ℹ️ เกี่ยวกับโครงงาน"])

with tab1:
    a, b, c = st.columns(3)
    a.metric(f"คาดการณ์ {target:%d/%m/%Y}", f"{pred:.1f} µg/m³", f"{pred - last:+.1f} จากเมื่อวาน")
    b.metric(f"ค่าล่าสุด {df.index[-1]:%d/%m/%Y}", f"{last:.1f} µg/m³")
    c.metric("ความคลาดเคลื่อนเฉลี่ย (MAE) ชุดทดสอบ", f"±{test['MAE']:.1f} µg/m³")
    name, kind = level(pred)
    getattr(st, kind)(f"ระดับที่คาด: **{name}** (เกณฑ์เฉลี่ย 24 ชม.: เกิน 37.5 µg/m³ ถือว่าเริ่มมีผลกระทบต่อสุขภาพ)")

    st.subheader("ค่าจริงเทียบกับที่โมเดลทำนายย้อนหลัง")
    st.line_chart(bt, height=340)
    done = bt.dropna()
    st.caption(f"ช่วง {done.index[0]:%d/%m} ถึง {done.index[-1]:%d/%m}: "
               f"MAE โมเดล {np.abs(done.iloc[:, 0] - done.iloc[:, 1]).mean():.2f} | "
               f"MAE Naive {np.abs(done.iloc[:, 0] - done.iloc[:, 2]).mean():.2f} µg/m³ "
               "(ช่วงสั้นมาก ใช้ดูภาพรวมเท่านั้น ผลประเมินจริงอยู่ในแท็บผลการทดลอง)")

    st.subheader("สภาพอากาศ 7 วันล่าสุดที่โมเดลใช้")
    wt = df.tail(7).rename(columns={"pm25": "PM2.5 (µg/m³)", "temp": "อุณหภูมิ (°C)",
                                    "humidity": "ความชื้น (%)", "precip": "ฝน (mm)", "wind": "ลม (km/h)"})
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
