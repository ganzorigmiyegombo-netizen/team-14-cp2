import math

import pandas as pd
import requests
import streamlit as st

# K-Means загварын параметр (дараалал: хоол, байр, зугаа, хадгаламжийн хувь)
MEAN = [0.181, 0.498, 0.0603, -0.2838]
SCALE = [0.0889, 0.2073, 0.0332, 0.4515]
CENTERS = [
    [-0.5191, -0.5986, -0.4963, 0.6596],
    [1.8231, 1.8947, 1.1769, -2.1368],
    [0.2819, 0.3877, 0.4405, -0.4124],
]
NAMES = ["Тэнцлийн орчим", "Өндөр дарамттай", "Дутагдалтай"]

ADVICE = {
    "Тэнцлийн орчим": "Орлого, зардлаа бүртгэж, бага ч гэсэн тогтмол хуримтлал үүсгээрэй.",
    "Дутагдалтай": "Сарын төсөв гаргаж, заавал биш зардлаа бууруулаарай.",
    "Өндөр дарамттай": "Байр зэрэг том зардлаа эргэн харж, орлогын боломж хайгаарай.",
}

# Зардлын ангилал ба жишээ дүн
EXPENSES = {
    "Байр, түрээс": 350_000, "Хоол хүнс": 300_000, "Тээвэр": 60_000,
    "Ном, хэрэгсэл": 30_000, "Зугаа цэнгэл": 80_000, "Хувийн арчилгаа": 40_000,
    "Технологи": 50_000, "Эрүүл мэнд": 30_000, "Бусад": 50_000,
}

st.title("Оюутны төсвийн туслах")
st.caption("Боловсролын зориулалттай. Санхүүгийн мэргэжлийн зөвлөгөө биш.")

# 1. Оролт
income = st.number_input("Сарын орлого + тэтгэлэг (₮)", min_value=0, value=1_000_000, step=10_000)
columns = st.columns(3)
spend = {}
for i, (name, example) in enumerate(EXPENSES.items()):
    spend[name] = columns[i % 3].number_input(name, min_value=0, value=example, step=10_000)

total = sum(spend.values())
if income == 0 or total == 0:
    st.info("Орлого, зардлаа оруулна уу.")
    st.stop()

# 2. Тооцоо ба бүлэг
balance = income - total
features = [spend["Хоол хүнс"] / income, spend["Байр, түрээс"] / income,
            spend["Зугаа цэнгэл"] / income, balance / income]
scaled = [(x - m) / s for x, m, s in zip(features, MEAN, SCALE)]
group = NAMES[min(range(3), key=lambda i: math.dist(scaled, CENTERS[i]))]
if balance >= 0:  # үлдэгдэлтэй хүнийг дутагдлын бүлэгт оруулахгүй
    group = "Тэнцлийн орчим"

left, right = st.columns(2)
left.metric("Нийт зардал", f"{total:,}₮")
right.metric("Үлдэгдэл", f"{balance:,}₮")
if balance < 0:
    st.warning("Зардал орлогоос их байна. Эхлээд дутагдлаа арилгаарай.")

st.subheader(f"Таны бүлэг: {group}")
st.write(ADVICE[group])
st.caption("Зардал орлогын хэдэн хувийг эзэлж байна вэ")
st.bar_chart(pd.Series(spend) / income * 100, horizontal=True)

# 3. Хуримтлалын зорилго
st.subheader("Хуримтлалын зорилго")
goal = st.number_input("Зорилтот дүн (₮)", min_value=0, value=600_000, step=50_000)
months = st.number_input("Хугацаа (сар)", min_value=1, value=6)
need = math.ceil(goal / months)
if balance >= need:
    st.success(f"Сард {need:,}₮ хадгалахад хүрнэ.")
else:
    st.warning(f"Сард {need:,}₮ хэрэгтэй, {need - balance:,}₮ дутуу байна.")

# 4. AI тайлбар (Gemini)
st.subheader("AI тайлбар")
st.caption("Зардлын хувь ба асуултыг Google Gemini руу илгээнэ. Хувийн мэдээлэл бүү бичээрэй.")
question = st.text_input("Асуулт", "Энэ үр дүнг тайлбарлаж, 3 алхам санал болго.", max_chars=300)

if st.button("AI-аас асуух"):
    percents = ", ".join(f"{name} {value / income:.0%}" for name, value in spend.items())
    prompt = (f"Бүлэг: {group}. Орлогоос үлдэх хувь: {balance / income:.0%}. "
              f"Зардал: {percents}. Асуулт: {question}")
    try:
        response = requests.post(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            headers={"x-goog-api-key": st.secrets["GEMINI_API_KEY"]},
            json={
                "model": "gemini-3.8-flash",
                "system_instruction": "Чи оюутанд санхүүгийн боловсрол олгох туслах. "
                                      "Монголоор товч, энгийн хариул. Шинэ тоо бүү зохио. "
                                      "Хөрөнгө оруулалт, зээлийн бүтээгдэхүүн бүү санал болго.",
                "input": prompt,
                "store": False,
            },
            timeout=60,
        )
        response.raise_for_status()
        answer = "".join(
            part["text"]
            for step in response.json()["steps"] if step["type"] == "model_output"
            for part in step["content"] if part["type"] == "text"
        )
        st.write(answer)
        except Exception as error:
        detail = str(error)
        if getattr(error, "response", None) is not None:
            detail = error.response.text[:500]
        key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if key:  # түлхүүрийг дэлгэцэнд харуулахгүй
            detail = detail.replace(key, "***")
        st.error(f"AI алдаа: {detail}")
