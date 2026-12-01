from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams["figure.dpi"] = 200
plt.rcParams["axes.unicode_minus"] = False

# шляхи
base_dir = Path(__file__).resolve().parent.parent
raw_dir = base_dir / "data" / "raw"
proc_dir = base_dir / "data" / "processed"
fig_dir = base_dir / "results" / "figures"
exp_dir = base_dir / "results" / "exports"

for d in [proc_dir, fig_dir, exp_dir]:
    d.mkdir(parents=True, exist_ok=True)

report = []


def out(msg=""):
    print(msg)
    report.append(str(msg))


def to_dt(s):
    try:
        return pd.to_datetime(s, format="mixed")
    except TypeError:
        return pd.to_datetime(s)


# завантаження даних
raw_act = pd.read_csv(raw_dir / "dailyActivity_merged.csv")
raw_sleep = pd.read_csv(raw_dir / "sleepDay_merged.csv")
raw_weight = pd.read_csv(raw_dir / "weightLogInfo_merged.csv")

out("Первинний огляд:")
for name, tbl in [
    ("dailyActivity_merged.csv", raw_act),
    ("sleepDay_merged.csv", raw_sleep),
    ("weightLogInfo_merged.csv", raw_weight),
]:
    out(f"{name}: {tbl.shape[0]}x{tbl.shape[1]}, Id={tbl['Id'].nunique()}, dup={int(tbl.duplicated().sum())}")
    na = tbl.isna().sum()
    na = na[na > 0]
    if len(na):
        for col, cnt in na.items():
            out(f"  NA {col}: {int(cnt)} ({cnt / len(tbl) * 100:.2f}%)")

out(f"TotalSteps == 0: {int((raw_act['TotalSteps'] == 0).sum())}, Calories <= 0: {int((raw_act['Calories'] <= 0).sum())}")

# очищення
act = raw_act.drop_duplicates().copy()
act_dup_cnt = len(act)
act = act[(act["TotalSteps"] > 0) & (act["Calories"] > 0)].copy()
act["Id"] = act["Id"].astype(str)
act["Date"] = to_dt(act["ActivityDate"]).dt.normalize()

sleep = raw_sleep.drop_duplicates().copy()
sleep_dup_cnt = len(sleep)
sleep["Id"] = sleep["Id"].astype(str)
sleep["Date"] = to_dt(sleep["SleepDay"]).dt.normalize()
sleep = sleep.groupby(["Id", "Date"], as_index=False).agg(
    TotalSleepRecords=("TotalSleepRecords", "sum"),
    TotalMinutesAsleep=("TotalMinutesAsleep", "sum"),
    TotalTimeInBed=("TotalTimeInBed", "sum"),
)

weight = raw_weight.drop_duplicates().drop(columns=["Fat"], errors="ignore").copy()
weight["Id"] = weight["Id"].astype(str)
weight["Date"] = to_dt(weight["Date"]).dt.normalize()
weight_daily = weight.groupby(["Id", "Date"], as_index=False).agg(
    WeightKg=("WeightKg", "mean"),
    BMI=("BMI", "mean"),
)

out("\nОчищення:")
out(f"dailyActivity: {len(raw_act)} -> {act_dup_cnt} -> {len(act)} ({len(act) / len(raw_act) * 100:.2f}%)")
out(f"sleepDay: {len(raw_sleep)} -> {sleep_dup_cnt}")
out(f"weightLogInfo: {len(weight)}, users={weight['Id'].nunique()}")
out(f"Період: {act['Date'].min().strftime('%Y-%m-%d')} .. {act['Date'].max().strftime('%Y-%m-%d')}")

# об'єднання таблиць і нові ознаки
df = act.merge(sleep, on=["Id", "Date"], how="left")
df = df.merge(weight_daily, on=["Id", "Date"], how="left")

df["Total_Active_Minutes"] = (
    df["VeryActiveMinutes"] + df["FairlyActiveMinutes"] + df["LightlyActiveMinutes"]
)
df["Sleep_Hours"] = np.round(df["TotalMinutesAsleep"] / 60.0, 2)

act_labels = [
    "Сидячий (<5 тис.)",
    "Малоактивний (5–7,5 тис.)",
    "Помірно активний (7,5–10 тис.)",
    "Активний (10+ тис.)",
]
df["Activity_Level"] = pd.cut(df["TotalSteps"], bins=[-1, 4999, 7499, 9999, np.inf], labels=act_labels)

sleep_labels = [
    "Недосип (<6 год)",
    "Помірний (6–7 год)",
    "Оптимальний (7–9 год)",
    "Надлишковий (>9 год)",
]
df["Sleep_Category"] = pd.cut(df["Sleep_Hours"], bins=[0, 6, 7, 9, 24], labels=sleep_labels)

days_ua = {
    0: "Понеділок",
    1: "Вівторок",
    2: "Середа",
    3: "Четвер",
    4: "П'ятниця",
    5: "Субота",
    6: "Неділя",
}
df["Day_Num"] = df["Date"].dt.dayofweek
df["Day_of_Week"] = pd.Categorical(df["Day_Num"].map(days_ua), categories=list(days_ua.values()), ordered=True)
df["Is_Weekend"] = np.where(df["Day_Num"] >= 5, "Вихідний", "Будній")

out(f"\nПісля merge: {df.shape[0]}x{df.shape[1]}, сон={int(df['Sleep_Hours'].notna().sum())}, вага={int(df['WeightKg'].notna().sum())}")

# описова статистика
num_cols = [
    "TotalSteps",
    "TotalDistance",
    "VeryActiveMinutes",
    "Total_Active_Minutes",
    "SedentaryMinutes",
    "Calories",
    "Sleep_Hours",
]
desc = df[num_cols].agg(
    ["mean", "median", "std", "min", lambda s: s.quantile(0.25), lambda s: s.quantile(0.75), "max"]
).T
desc.columns = ["Середнє", "Медіана", "Ст. відх.", "Min", "Q1 (25%)", "Q3 (75%)", "Max"]
desc = desc.round(2)
desc.to_csv(exp_dir / "descriptive_stats.csv")

out("\nОписова статистика:")
out(desc.to_string())

# викиди (IQR)
out("\nВикиди (IQR):")
iqr_list = []
for col in ["TotalSteps", "Calories", "SedentaryMinutes", "Sleep_Hours"]:
    s = df[col].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    cnt = int(((s < lo) | (s > hi)).sum())
    pct = cnt / len(s) * 100
    iqr_list.append({
        "Показник": col,
        "Q1": round(q1, 2),
        "Q3": round(q3, 2),
        "IQR": round(iqr, 2),
        "Нижня межа": round(lo, 2),
        "Верхня межа": round(hi, 2),
        "Викидів": cnt,
        "Частка_%": round(pct, 2),
    })
    out(f"  {col}: Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}, [{lo:.2f}; {hi:.2f}], викидів={cnt} ({pct:.2f}%)")
pd.DataFrame(iqr_list).to_csv(exp_dir / "iqr_outliers.csv", index=False)

# групування
by_act = df.groupby("Activity_Level", observed=False, as_index=False).agg(
    Days=("Date", "count"),
    Mean_Steps=("TotalSteps", "mean"),
    Mean_Calories=("Calories", "mean"),
    Median_Calories=("Calories", "median"),
    Mean_Active_Min=("Total_Active_Minutes", "mean"),
    Mean_Sedentary_Min=("SedentaryMinutes", "mean"),
    Mean_Sleep_Hours=("Sleep_Hours", "mean"),
)
by_act["Share_Days_%"] = np.round(by_act["Days"] / len(df) * 100, 2)
by_act = by_act.round(2)
by_act.to_csv(exp_dir / "by_activity_level.csv", index=False)

out("\nЗа рівнем активності:")
out(by_act.to_string(index=False))

by_day = df.groupby("Day_of_Week", observed=False, as_index=False).agg(
    Days=("Date", "count"),
    Mean_Steps=("TotalSteps", "mean"),
    Mean_Calories=("Calories", "mean"),
    Mean_Sleep_Hours=("Sleep_Hours", "mean"),
).round(2)
by_day.to_csv(exp_dir / "by_weekday.csv", index=False)

out("\nПо днях тижня:")
out(by_day.to_string(index=False))

by_wknd = df.groupby("Is_Weekend", as_index=False).agg(
    Days=("Date", "count"),
    Mean_Steps=("TotalSteps", "mean"),
    Mean_Calories=("Calories", "mean"),
    Mean_Sleep_Hours=("Sleep_Hours", "mean"),
).round(2)
out("\nБудні / вихідні:")
out(by_wknd.to_string(index=False))

by_sleep = df.dropna(subset=["Sleep_Category"]).groupby("Sleep_Category", observed=False, as_index=False).agg(
    Days=("Date", "count"),
    Mean_Steps=("TotalSteps", "mean"),
    Mean_Calories=("Calories", "mean"),
    Mean_Sedentary_Min=("SedentaryMinutes", "mean"),
).round(2)
by_sleep.to_csv(exp_dir / "by_sleep_category.csv", index=False)

out("\nЗа тривалістю сну:")
out(by_sleep.to_string(index=False))

# зведена таблиця
pivot_cal = pd.pivot_table(
    df,
    index="Activity_Level",
    columns="Is_Weekend",
    values="Calories",
    aggfunc="mean",
    observed=False,
).round(1)
pivot_cal["Загалом"] = df.groupby("Activity_Level", observed=False)["Calories"].mean().round(1)
pivot_cal.to_csv(exp_dir / "pivot_activity_weekend.csv")

out("\nЗведена таблиця (калорії):")
out(pivot_cal.to_string())

# підгрупа ваги та ІМТ
w_sorted = weight.sort_values(["Id", "Date"])
user_weight = w_sorted.groupby("Id", as_index=False).agg(
    Logs=("WeightKg", "count"),
    Start_Weight=("WeightKg", "first"),
    End_Weight=("WeightKg", "last"),
    Avg_Weight=("WeightKg", "mean"),
    Avg_BMI=("BMI", "mean"),
)
user_weight["Weight_Change_kg"] = np.round(user_weight["End_Weight"] - user_weight["Start_Weight"], 2)
user_weight["BMI_Category"] = pd.cut(
    user_weight["Avg_BMI"],
    bins=[0, 18.5, 25, 30, 100],
    labels=["Недостатня вага", "Норма", "Надлишкова вага", "Ожиріння"],
)
user_avg = df.groupby("Id", as_index=False).agg(
    Avg_Steps=("TotalSteps", "mean"),
    Avg_Calories=("Calories", "mean"),
)
user_weight = user_weight.merge(user_avg, on="Id", how="left").round(2).sort_values("Logs", ascending=False)
user_weight.to_csv(exp_dir / "weight_subgroup.csv", index=False)

out("\nПідгрупа ваги та ІМТ:")
out(user_weight.to_string(index=False))

# рейтинг користувачів
users = (
    df.groupby("Id", as_index=False)
    .agg(
        Active_Days=("Date", "count"),
        Avg_Steps=("TotalSteps", "mean"),
        Avg_Calories=("Calories", "mean"),
        Avg_Active_Min=("Total_Active_Minutes", "mean"),
        Avg_Sedentary_Min=("SedentaryMinutes", "mean"),
        Avg_Sleep_Hours=("Sleep_Hours", "mean"),
    )
    .merge(user_weight[["Id", "Avg_Weight", "Avg_BMI", "BMI_Category"]], on="Id", how="left")
    .round(2)
)
users["Norm_10k_Status"] = np.where(users["Avg_Steps"] >= 10000, "Виконує норму 10k+", "Нижче 10k")
users.to_csv(proc_dir / "tableau_user_summary.csv", index=False)

out("\nТоп-5 за кроками:")
out(users.nlargest(5, "Avg_Steps")[["Id", "Active_Days", "Avg_Steps", "Avg_Calories"]].to_string(index=False))
out("\nНайнижча активність (5):")
out(users.nsmallest(5, "Avg_Steps")[["Id", "Active_Days", "Avg_Steps", "Avg_Calories"]].to_string(index=False))

# кореляція
corr = df[num_cols].corr().round(3)
corr.to_csv(exp_dir / "correlation_matrix.csv")

out("\nКореляція (Пірсон):")
out(corr.to_string())

# графік 1: розподіли
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

sns.histplot(df["TotalSteps"], bins=30, kde=True, color="#4C78A8", ax=axes[0])
axes[0].axvline(df["TotalSteps"].mean(), color="#E45756", linestyle="--", linewidth=1.8,
                label=f"Середнє: {df['TotalSteps'].mean():,.0f}")
axes[0].axvline(df["TotalSteps"].median(), color="#2CA02C", linestyle=":", linewidth=2.0,
                label=f"Медіана: {df['TotalSteps'].median():,.0f}")
axes[0].set_title("Розподіл денної кількості кроків", fontweight="bold")
axes[0].set_xlabel("Кількість кроків за день")
axes[0].set_ylabel("Кількість днів")
axes[0].legend()

sns.histplot(df["Calories"], bins=30, kde=True, color="#F58518", ax=axes[1])
axes[1].axvline(df["Calories"].mean(), color="#E45756", linestyle="--", linewidth=1.8,
                label=f"Середнє: {df['Calories'].mean():,.0f} ккал")
axes[1].axvline(df["Calories"].median(), color="#2CA02C", linestyle=":", linewidth=2.0,
                label=f"Медіана: {df['Calories'].median():,.0f} ккал")
axes[1].set_title("Розподіл денних енерговитрат", fontweight="bold")
axes[1].set_xlabel("Витрачені калорії, ккал")
axes[1].set_ylabel("Кількість днів")
axes[1].legend()

plt.suptitle("Розподіл базових показників активності та енерговитрат", fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(fig_dir / "fig1_distributions.png", bbox_inches="tight")
plt.close()

# графік 2: динаміка по днях
daily = df.groupby("Date", as_index=False).agg(
    Mean_Steps=("TotalSteps", "mean"),
    Mean_Calories=("Calories", "mean"),
).sort_values("Date")
daily["Steps_MA7"] = daily["Mean_Steps"].rolling(7, min_periods=1).mean()
daily["Cal_MA7"] = daily["Mean_Calories"].rolling(7, min_periods=1).mean()
daily.round(2).to_csv(exp_dir / "daily_trend.csv", index=False)

fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True)

axes[0].plot(daily["Date"], daily["Mean_Steps"], color="#4C78A8", alpha=0.55, marker="o", markersize=4, label="Середнє за день")
axes[0].plot(daily["Date"], daily["Steps_MA7"], color="#1F4E79", linewidth=2.3, label="Ковзне середнє (7 днів)")
axes[0].set_ylabel("Кроки / день", fontweight="bold")
axes[0].set_title("Динаміка середньої кількості кроків та енерговитрат (квітень–травень 2016)", fontweight="bold", pad=10)
axes[0].legend(loc="upper right")

axes[1].plot(daily["Date"], daily["Mean_Calories"], color="#F58518", alpha=0.55, marker="o", markersize=4, label="Середнє за день")
axes[1].plot(daily["Date"], daily["Cal_MA7"], color="#B24A00", linewidth=2.3, label="Ковзне середнє (7 днів)")
axes[1].set_ylabel("Калорії / день, ккал", fontweight="bold")
axes[1].set_xlabel("Дата")
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
axes[1].xaxis.set_major_locator(mdates.DayLocator(interval=3))
axes[1].legend(loc="upper right")

plt.tight_layout()
plt.savefig(fig_dir / "fig2_daily_trend.png", bbox_inches="tight")
plt.close()

# графік 3: дні тижня
fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
colors = ["#4C78A8"] * 5 + ["#E45756", "#E45756"]

b1 = axes[0].bar(by_day["Day_of_Week"], by_day["Mean_Steps"], color=colors)
axes[0].set_title("Середня кількість кроків по днях тижня", fontweight="bold")
axes[0].set_ylabel("Кроки / день")
axes[0].tick_params(axis="x", rotation=25)
axes[0].set_ylim(0, by_day["Mean_Steps"].max() * 1.15)
for bar in b1:
    h = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2, h + 150, f"{h:,.0f}", ha="center", va="bottom", fontsize=8.5)

b2 = axes[1].bar(by_day["Day_of_Week"], by_day["Mean_Calories"], color=colors)
axes[1].set_title("Середні витрати калорій по днях тижня", fontweight="bold")
axes[1].set_ylabel("Калорії / день, ккал")
axes[1].tick_params(axis="x", rotation=25)
axes[1].set_ylim(0, by_day["Mean_Calories"].max() * 1.15)
for bar in b2:
    h = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width() / 2, h + 40, f"{h:,.0f}", ha="center", va="bottom", fontsize=8.5)

plt.suptitle("Активність у будні (синій) та вихідні (червоний)", fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(fig_dir / "fig3_weekday_activity.png", bbox_inches="tight")
plt.close()

# графік 4: кроки vs калорії
r_val = df["TotalSteps"].corr(df["Calories"])
plt.figure(figsize=(10.5, 5.6))
sns.scatterplot(
    data=df,
    x="TotalSteps",
    y="Calories",
    hue="Activity_Level",
    palette="viridis",
    alpha=0.72,
    s=45,
)
sns.regplot(
    data=df,
    x="TotalSteps",
    y="Calories",
    scatter=False,
    color="#D62728",
    line_kws={"linestyle": "--", "linewidth": 2.2},
)
plt.title(f"Залежність витрачених калорій від кількості кроків (r = {r_val:.2f})", fontweight="bold", pad=12)
plt.xlabel("Кількість кроків за день")
plt.ylabel("Витрачені калорії, ккал")
plt.legend(title="Рівень активності", loc="lower right")
plt.tight_layout()
plt.savefig(fig_dir / "fig4_steps_calories_scatter.png", bbox_inches="tight")
plt.close()

# графік 5: теплова карта кореляцій
labels_ua = [
    "Кроки",
    "Дистанція\n(км)",
    "Інтенсивна\nактивн. (хв)",
    "Уся активн.\n(хв)",
    "Сидячий\nчас (хв)",
    "Калорії\n(ккал)",
    "Сон\n(год)",
]
corr_plot = corr.copy()
corr_plot.index = labels_ua
corr_plot.columns = labels_ua

plt.figure(figsize=(8.6, 6.8))
sns.heatmap(
    corr_plot,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
)
plt.title("Кореляційна матриця біометричних показників (Пірсон)", fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig(fig_dir / "fig5_correlation_heatmap.png", bbox_inches="tight")
plt.close()

# експорт для Tableau і текстовий звіт
tableau_cols = [
    "Id",
    "Date",
    "Day_of_Week",
    "Is_Weekend",
    "TotalSteps",
    "TotalDistance",
    "VeryActiveMinutes",
    "Total_Active_Minutes",
    "SedentaryMinutes",
    "Calories",
    "Activity_Level",
    "Sleep_Hours",
    "Sleep_Category",
    "WeightKg",
    "BMI",
]
tableau_daily = df[tableau_cols].copy()
tableau_daily["Date"] = tableau_daily["Date"].dt.strftime("%Y-%m-%d")
tableau_daily.to_csv(proc_dir / "tableau_daily_biometrics.csv", index=False)

with open(exp_dir / "analysis_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(report))

print("\nЕкспорт завершено.")