# Contributing

Thanks for your interest. This is a research simulation repository;
contributions that improve correctness, reproducibility, or clarity are
welcome.

## Development setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest ruff
```

## Before opening a pull request

1. Run the linter and the full test suite:

   ```bash
   ruff check .
   python3 -m pytest -q
   python3 tests/test_smoke.py
   ```

2. Run the fast reproduction check (does not overwrite committed
   results):

   ```bash
   python3 reproduce.py
   ```

3. If you change a simulation or a headline number, regenerate the
   affected results with `python3 reproduce.py --full` (the survival
   simulation additionally needs the cohort CSV; see the README),
   commit the updated `results/` and `figures/`, and update every
   number quoted in the README to match the new results JSON.

4. Keep changes prespecified where possible: new scenarios should state
   their data-generating mechanism, seeds, and replicate counts in the
   README methods section, and report Monte Carlo standard errors.

## Reporting issues

Please include the command you ran, your Python and package versions
(`pip freeze`), and the smallest input that reproduces the problem.
Do not include patient-level data beyond the public cohort identifiers
already in `results/oof_scores.csv`.
