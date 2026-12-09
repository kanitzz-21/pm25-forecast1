"""ดึง PM2.5 และสภาพอากาศรายชั่วโมงของกรุงเทพฯ จาก Open-Meteo แล้วสรุปเป็นรายวัน
PM2.5 เป็นค่าประมาณจากแบบจำลอง CAMS (ไม่ใช่สถานีตรวจวัด)"""
import numpy as np
import pandas as pd
import requests

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"   # ข้อมูลอดีต (ล่าช้าราว 5 วัน)
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"          # ข้อมูล 90 วันล่าสุด
WEATHER = "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m"
LAT, LON = 13.7563, 100.5018
COLS = ["pm25", "temp", "humidity", "precip", "wind"]


def _hourly(url, start, end, hourly):
    r = requests.get(url, params={"latitude": LAT, "longitude": LON, "hourly": hourly,
                                  "start_date": str(start), "end_date": str(end),
                                  "timezone": "Asia/Bangkok"}, timeout=60)
    r.raise_for_status()
    h = r.json()["hourly"]
    return pd.DataFrame({k: pd.to_numeric(pd.Series(h[k]), errors="coerce").to_numpy() for k in hourly.split(",")},
                        index=pd.to_datetime(h["time"]))


def _daily(df, how):
    g = df.resample("D")
    out = pd.DataFrame({c: getattr(g[c], how.get(c, "mean"))() for c in df.columns})
    return out.where(g.count() >= 18)  # วันที่ข้อมูลไม่ครบ 18 ชม. ถือว่าขาดหาย


def fetch_dataset(start, end, recent=False):
    """คืน DataFrame รายวัน คอลัมน์ COLS  (recent=True ใช้ API ข้อมูลล่าสุดสำหรับเว็บแอป)"""
    pm = _daily(_hourly(AQ_URL, start, end, "pm2_5"), {})
    pm.columns = ["pm25"]
    w = _daily(_hourly(FORECAST_URL if recent else ARCHIVE_URL, start, end, WEATHER),
               {"precipitation": "sum"})
    w.columns = ["temp", "humidity", "precip", "wind"]
    w["precip"] = np.log1p(w["precip"])  # ฝนมีการกระจายเบ้ จึงใช้ log
    df = pm.join(w, how="inner")[COLS]
    valid = df.dropna(subset=["pm25"]).index
    return df.loc[valid.min():valid.max()].rename_axis("date")
