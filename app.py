import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import keras
import numpy as np
import streamlit as st
from data import fetch_dataset

st.set_page_config(page_title="PM2.5 Forecast", page_icon="🌫️")
st.title("🌫️ พยากรณ์ PM2.5 กรุงเทพฯ ล่วงหน้า 1 วัน")

meta = json.load(open("meta.json"))
model = st.cache_resource(keras.models.load_model)("model.keras")
today = datetime.now(ZoneInfo("Asia/Bangkok")).date()

@st.cache_data(ttl=3600)
def recent(day):
    return fetch_dataset(day - timedelta(days=40), day - timedelta(days=1), recent=True)

try:
    df = recent(today).asfreq("D").ffill()
except Exception:
    st.error("ดึงข้อมูลไม่สำเร็จ โปรดลองใหม่ภายหลัง")
    st.stop()
w, cols = meta["window"], meta["features"]
if len(df) < w:
    st.error("ข้อมูลย้อนหลังไม่พอสำหรับพยากรณ์")
    st.stop()

x = np.stack([(df[c].to_numpy()[-w:] - meta["mean"][c]) / meta["std"][c] for c in cols], axis=1)
pred = float(model.predict(x[None], verbose=0)[0, 0]) * meta["std"]["pm25"] + meta["mean"]["pm25"]
pred = max(pred, 0.0)
target = df.index[-1].date() + timedelta(days=1)
st.metric(f"ค่าเฉลี่ย PM2.5 ที่คาดของวันที่ {target:%d/%m/%Y}", f"{pred:.1f} µg/m³")
if pred > 37.5:  # ค่ามาตรฐานเฉลี่ย 24 ชม. ของไทย
    st.warning("คาดว่าเกินค่ามาตรฐาน 37.5 µg/m³ ควรลดกิจกรรมกลางแจ้ง")
else:
    st.success("คาดว่าไม่เกินค่ามาตรฐาน 37.5 µg/m³")
st.caption(f"ข้อมูลล่าสุดที่ใช้: {df.index[-1]:%d/%m/%Y}")
st.line_chart(df["pm25"].tail(30))

test = meta["metrics"][meta["best"]]["test"]
st.caption(f"โมเดล {meta['best']} | MAE บนชุดทดสอบ {test['MAE']:.2f} µg/m³ | "
           "ข้อมูล: Open-Meteo / CAMS (ค่าประมาณจากแบบจำลอง ไม่ใช่สถานีตรวจวัด) "
           "ใช้เพื่อการศึกษา โปรดยึดประกาศของกรมควบคุมมลพิษ")
