# To-dos (only you can do these)

1. **Set up and run it once on your Mac** (about 5 minutes):
   ```bash
   cd ~/Desktop/internships/"markets project"
   python3 -m venv .venv && source .venv/bin/activate
   pip install --upgrade pip && pip install -r requirements.txt
   pytest
   python scripts/download_data.py
   python scripts/run_backtest.py
   ```
   Then tell Claude it's done. Claude will read `results/summary.md` and put the
   real numbers into the README and the study notes.
2. **Read `STUDY_NOTES.md`** (about an hour) and do the "things to do live" list at the end.
3. **Put it on GitHub** (private first): `git init && git add . && git commit -m "Bitcoin trend-following backtest"`,
   create the repo on GitHub, push. The data folder is git-ignored on purpose.
4. **Add the CV bullet** once you're happy you can explain every number.
