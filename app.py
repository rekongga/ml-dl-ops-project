from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


EXAMPLES = Path(__file__).parent / "examples"
st.set_page_config(page_title="Airbnb London", layout="wide")
st.title("Прогноз стоимости аренды в Лондоне")
st.caption("Цена за ночь · Сравнение двух выборок")


def read_prices(upload, date, key):
    source = EXAMPLES / f"{date}.csv" if upload is None else upload
    try:
        content = source.read_bytes() if upload is None else upload.getvalue()
        header = content.decode("utf-8-sig").splitlines()[0]
        sep = max([";", ",", "\t"], key=header.count)
        frame = pd.read_csv(source, sep=sep, encoding="utf-8-sig")
    except (ValueError, OSError, IndexError, pd.errors.ParserError):
        st.error("Не удалось прочитать CSV. Проверьте кодировку UTF-8 и заголовки.")
        return None
    if frame.empty:
        st.error("В файле нет строк с данными.")
        return None

    names = ["predicted_price", "prediction", "predictions", "y_pred", "pred", "price"]
    cols = list(frame.columns)
    preferred = next((c for c in names if c in cols), cols[0])
    col = st.selectbox("Столбец с прогнозом", cols, index=cols.index(preferred), key=key)
    values = frame[col].astype(str).str.strip().str.replace(",", ".", regex=False)
    prices = pd.to_numeric(values, errors="coerce")
    prices = prices[np.isfinite(prices) & (prices >= 0)]
    if prices.empty:
        st.error("Выберите столбец с числовыми ценами.")
        return None
    if len(prices) < len(frame):
        st.warning(f"Пропущено строк без корректной цены: {len(frame) - len(prices)}")
    return prices


samples = {}
for panel, title, date in zip(st.columns(2), ["Базовая", "Новая"], ["2026-06-19", "2026-09-17"]):
    with panel:
        st.subheader(title)
        upload = st.file_uploader("Загрузить CSV", type="csv", key=date)
        st.caption(f"Пример: {date}" if upload is None else upload.name)
        samples[title] = read_prices(upload, date, title)

if any(values is None for values in samples.values()):
    st.stop()

base, current = samples.values()
st.divider()
for panel, label, statistic in zip(
    st.columns(4),
    ["Объекты", "Средняя цена", "Медиана", "90-й процентиль"],
    [len, np.mean, np.median, lambda x: x.quantile(0.9)],
):
    before, after = statistic(base), statistic(current)
    fmt = ",d" if label == "Объекты" else ",.2f"
    panel.metric(label, format(after, fmt), format(after - before, "+" + fmt), delta_color="off")
st.caption("Показатели новой выборки и разница с базовой.")

st.subheader("Распределение прогнозов")
bins = [0, 100, 150, 200, 250, 300, 400, 600, 1000, np.inf]
labels = ["0–100", "100–150", "150–200", "200–250", "250–300", "300–400",
          "400–600", "600–1000", "1000+"]
shares = {}
for name, prices in samples.items():
    groups = pd.cut(prices, bins, labels=labels, right=False)
    shares[name] = groups.value_counts(sort=False, normalize=True) * 100
colors = ["#3066BE", "#D56832"]
st.bar_chart(pd.DataFrame(shares), stack=False, sort=False, color=colors,
             x_label="Цена за ночь", y_label="Доля объектов, %")

st.subheader("Цена по процентилям")
levels = np.arange(1, 100)
quantiles = pd.DataFrame({name: prices.quantile(levels / 100).to_numpy()
                          for name, prices in samples.items()}, index=levels)
st.line_chart(quantiles, color=colors, x_label="Процентиль", y_label="Цена за ночь")
st.caption("50-й процентиль соответствует медиане. У 90% объектов цена не выше 90-го процентиля.")

summary = pd.DataFrame({name: prices.describe() for name, prices in samples.items()})
summary.index = ["Объекты", "Среднее", "Стандартное отклонение", "Минимум",
                 "25%", "Медиана", "75%", "Максимум"]
st.dataframe(summary.round(2), width="stretch")
