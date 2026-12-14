# Building the Tableau Public dashboard

The Dash app is the agent. This folder is the BI side: clean CSV extracts you can turn into a
Tableau Public dashboard in about an hour, so the portfolio shows both coding and BI skills.

All files are synthetic data. Re-create them any time with `python scripts/export_tableau.py`.

## The files

| File | Grain | Use it for |
|---|---|---|
| `daily_summary.csv` | date x city x payee type x category | KPIs, daily trend, map, category mix |
| `flagged_transactions.csv` | one row per flagged payment | the case list, risk bands, tooltips with the evidence |
| `rule_hits.csv` | one row per (flagged payment, rule) | "which rules fire most" bar chart |
| `hourly_profile.csv` | weekday x hour | flag-rate heatmap |
| `merchant_daily.csv` | merchant x date | merchant spike chart |
| `model_performance.csv`, `scenario_recall.csv` | tiny | a "how good is the detector" panel |

## 1. Get Tableau Public

Make a free account at public.tableau.com. Either download **Tableau Public** (the desktop app) or
use **Create > Web Authoring** on the site. Both can only save to your public profile, which is fine
here because the data is synthetic.

## 2. Connect the data

1. Connect to `daily_summary.csv` (Text file).
2. Add the other CSVs as separate data sources (Data > New Data Source). Keeping them separate is
   simpler than joining, because they have different grains.
3. Check the types: `date` should be a Date, `hour` a whole number, amounts Number (decimal).
   Set `city` to the geographic role City and `state` to State/Province.

## 3. Build the sheets

1. **KPI tiles** (daily_summary): four sheets, each a single big number: SUM(payments),
   SUM(amount_inr), SUM(flagged_payments), and a calculated field
   `Flag rate = SUM([flagged_payments]) / SUM([payments])` formatted as a percentage.
2. **Daily trend** (daily_summary): `date` (continuous, exact date) on Columns, SUM(payments) on Rows
   as bars. Duplicate it for SUM(flagged_payments) in a second sheet. Don't put both on one dual axis:
   two small charts stacked one above the other are easier to read. Add an annotation on 8 Nov (Diwali).
3. **Flags by rule** (rule_hits): `rule` on Rows, CNT(txn_id) on Columns, sorted descending.
4. **When fraud happens** (hourly_profile): `hour` on Columns, `weekday` on Rows, Square marks,
   colour = AVG(flag_rate) with a single-hue sequential palette. The small hours light up.
5. **Merchant spikes** (merchant_daily): filter to the top 10 merchants by SUM(first_time_customers),
   `date` on Columns, SUM(payments) on Rows, line marks, `payee_name` on Detail. The fake merchants
   (VPAs starting with `fm`) jump from zero.
6. **Case list** (flagged_transactions): a text table of txn_id, timestamp, payer, payee, amount,
   risk_band, rules. Put `evidence` in the tooltip so hovering a row shows why it was flagged.
   Colour `risk_band` Medium / High / Critical.
7. **Map** (daily_summary): `city` on Detail, SUM(flagged_payments) as size.
8. **Detector quality** (model_performance): a text table of detector, precision, recall, f1.

## 4. Assemble the dashboard

- Size: Automatic, or 1200 x 900.
- Top row: title ("UPI Fraud & Anomaly Monitor, synthetic data"), the four KPI tiles.
- Middle: daily trend charts on the left, flags by rule on the right.
- Bottom: heatmap, merchant spikes, case list.
- Add a `date` filter and a `city` filter, and set them to "Apply to worksheets > All using this data source".
- Use a sheet as a filter: clicking a rule in "Flags by rule" filters the case list
  (Dashboard > Actions > Add Action > Filter).
- Add a text box: "Detector: 11 rules + Isolation Forest. Precision and recall in the performance panel.
  Code: github.com/madhumitha86/upi-fraud-agent".

## 5. Publish

- Desktop app: File > Save to Tableau Public As..., sign in, give it a name.
- Web authoring: File > Publish.
- On your profile, open the viz, then Edit Details: add a description and the GitHub link, and tick
  "Show viz on profile".
- Copy the share link into the README (the `Tableau Public dashboard` line) and your resume.
