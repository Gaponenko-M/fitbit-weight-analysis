# Статистичний аналіз факторів зниження маси тіла, фізичної активності та енергетичного балансу

Курсова робота з дисципліни «Мови програмування для аналізу даних».

## Мета проєкту
Дослідити зв’язок між фізичною активністю, тривалістю сну, енергетичними витратами та показниками маси тіла й ІМТ на основі відкритих біометричних даних.

## Набір даних
- **FitBit Fitness Tracker Data** ([Kaggle: arashnic/fitbit](https://www.kaggle.com/datasets/arashnic/fitbit)), період 12.04.2016 – 12.05.2016:
  - `data/raw/dailyActivity_merged.csv` — денна активність та енерговитрати (33 користувачі, 940 записів)
  - `data/raw/sleepDay_merged.csv` — тривалість сну (24 користувачі, 413 записів)
  - `data/raw/weightLogInfo_merged.csv` — маса тіла та ІМТ (8 користувачів, 67 записів)

## Структура проєкту
- `data/raw/` — вихідні CSV-таблиці
- `data/processed/` — підготовлені таблиці для Tableau Public
- `notebooks/analysis.ipynb` — Jupyter Notebook із повним аналізом і графіками
- `src/run_analysis.py` — Python-скрипт для відтворення розрахунків та експорту
- `results/figures/` — 5 візуалізацій (Matplotlib, Seaborn)
- `results/exports/` — підсумкові CSV-таблиці та текстовий звіт
- `tableau/dashboard.png` — скриншот дашборда Tableau Public

## Інструменти
Python 3, Pandas, NumPy, Matplotlib, Seaborn, Jupyter Notebook, Tableau Public.

## Запуск проєкту

    python -m venv venv
    .\venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python src/run_analysis.py

Для перегляду покрокового аналізу відкрийте `notebooks/analysis.ipynb` у Jupyter Notebook або VS Code.

## Інтерактивний дашборд
- **Tableau Public:** https://public.tableau.com/views/FitBit_Activity_Calories_Dashboard_17961056721880/sheet3
- Локальний скриншот панелі: `tableau/dashboard.png`

## Основні результати
- Після очищення сформовано масив із 863 активних днів спостережень (33 користувачі), об’єднаних із 410 записами сну та 67 замірами ваги.
- Середня активність становить 8 319 кроків/день (медіана — 8 053), середні енерговитрати — 2 361 ккал/день (медіана — 2 220 ккал).
- В активні дні (10+ тис. кроків) середні витрати сягають 2 744 ккал проти 1 858 ккал у сидячі дні (<5 тис. кроків).
- Зафіксовано додатну кореляцію між кількістю кроків та калоріями (r = 0,56) і між інтенсивною активністю та калоріями (r = 0,61).


