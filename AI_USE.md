# How we used AI, and how we checked it

**Tools:** Claude (Anthropic), in one chat session on 10 December 2026 (about 4:20 pm to 11 pm ET), and ChatGPT (OpenAI), for help revising this disclosure.
**Used by:** Nicolae Jumbei, for the team.

**Being clear about how much:** Our team did the capstone work. We used Claude to help plan the project, compare datasets, suggest and draft code, and draft parts of the documentation and report. The team chose the topic (course topic 4: retention and churn), selected the dataset from the AI’s shortlist, downloaded it, worked on the implementation, ran the experiments, reviewed the results, and decided what to include in the final submission. Every team member must be able to explain every part.

_Teammates: add your own entries at the end (any other AI tool you used, anything you checked yourself)._

## 1. Main prompts

| # | What we asked (summary) | What the AI produced | Used? |
|---|---|---|---|
| 1 | Shared the capstone brief: "I have to do this today" | A checklist and a plan for the evening | Yes |
| 2 | "Our topic is retention, loyalty and churn. Give me ideas and datasets" | 7 datasets compared by license and fit (UCI Online Retail II, Dunnhumby, IBM Telco, KKBox, Olist, a bakery dataset, CDNOW) | Yes: picked Online Retail II |
| 3 | "Do we need to find a client and get their store data?" | Explanation that a public dataset from a real shop is enough and that a real-shop pilot goes in the recommendation | Yes |
| 4 | Help build the system | Draft code for `src/`, covering cleaning, features, the churn label, rules, 3 models, the profit metric, checks, charts, and the demo | Yes, as implementation assistance. The team reviewed and ran the code |
| 5 | "Tell me all about this data" | Data summary (rows, customers, cleaning, seasonality) | Yes, in the report |
| 6 | "Make the GitHub clean and simple, we are students" | Suggestions for fewer files, simpler code, and a clearer README | Yes. The team checked that the results matched before and after |
| 7 | Help draft the README, this log, and the report | Draft text based on the files in `reports/tables/` | Yes, reviewed by the team |
| 8 | Revise the older version of this log to describe AI assistance and the team’s work accurately | Revised wording for `AI_USE.md` | Yes, for this disclosure |

## 2. Important decisions

| Decision | Suggested by | Decided by |
|---|---|---|
| Dataset: UCI Online Retail II (CC BY 4.0) | AI (shortlist of 7) | Team |
| Churn = no purchase in the next 90 days, using the last 12 months to describe each customer | AI | Team agreed |
| Use campaign profit as the primary metric | AI | Team agreed |
| Evaluation contract: the model must beat the best simple rule by 10% on validation | AI | Team agreed |
| Keep the original threshold and report that the 9.4% improvement fell short of 10% | AI pointed it out | Team |

## 3. What we checked

1. **The contract was set before seeing real results.** `src/config.py` (10% bar, budget, costs) was written and the code was tested on synthetic data before the real dataset was loaded (about 4:26 pm vs 4:29 pm). The chat records the sequence. The repository was created later.
2. **Same data for everyone.** `get_data.py` checks the file's SHA-256 fingerprint. `reports/tables/cleaning_log.json` counts the rows after each cleaning step (1,067,371 raw to 794,165 clean, 5,875 customers).
3. **Checks for data leakage.** Features only use purchases before the snapshot date. The label only uses the 90 days after it. The training months end before the validation and test months begin.
4. **Test month used once**, after choosing the model on the validation month.
5. **Fresh copy test.** We cloned the repository into an empty folder, installed dependencies from `requirements.txt`, and ran the project. The results matched exactly. Running it twice gave identical numbers.
6. **Results matched after simplification.** We compared every table in `reports/tables/` with the previous version. All numbers were identical.
7. **Every team member reproduces the result** (to complete, write your name, date and result):
   - Nicolae Jumbei, 10 Dec, Google Colab: ____
   - Miguel Eugene del Olmo, 10 Dec: reproduced £10,700
   - Jose Vila Rouco, 10 Dec, Google Colab and Mac: reproduced £10,700

## 4. Mistakes and fixes

| What went wrong | How we found it | Fix |
|---|---|---|
| The AI could not download the dataset (its network blocked the UCI site) | Download error | Nick downloaded it manually. `get_data.py` and the README include instructions for obtaining the data |
| **The profit formula missed the cost of vouchers given to customers who would have stayed anyway.** Our list contacts 567 of them in the test month | AI review before drafting the report | Added check R5. With a percentage discount, every strategy loses money. With a fixed £5 to £10 voucher, the result holds. The recommendation now specifies the voucher. R5 was added after the main results and kept separate from model selection |
| Gradient boosting gave slightly different test numbers on the first run and later runs | Comparing a fresh copy with the original | Tiny rounding differences came from reading the data directly from Excel versus reading it from the saved CSV. The code now always reads the saved CSV and uses one CPU thread. Fresh and repeated runs match exactly |
| The cleaning log was only saved on the first run | Code review | Fixed in `src/data.py` |
| The trained model file is 31 MB | File size check | The repository uses `run_experiments` to recreate the model in about a minute |
| In the chat, the AI rounded one number incorrectly (said "+£1,800" for a value of £1,772) | Re-reading the results table | The report uses the exact table values |
| Picking customers by "most likely to leave" loses money | Experiment E2 | We kept this negative result in the report and rank customers by chance of leaving × value |
| The model's probabilities are too high before Christmas | Calibration check | We reported this as a limitation. The decision uses the customer ranking |

## 5. What the AI did not do

- All reported results come from the public dataset and the code in this repository.
- Each team member writes their own individual contribution statement in `CONTRIBUTIONS.md`.

## 6. Teammates' additional AI use

- **Jose Vila Rouco:** used an AI assistant to build a full, independent second implementation of the pipeline on the same data, as a cross-check. It reached the same verdict (keep the recency × value rule). That version is not part of this repository.
