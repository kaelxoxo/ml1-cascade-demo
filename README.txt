LIVE DEMO: confidence-gated XGBoost -> TabPFN v2 cascade (our proposed model, M4)
===================================================================================

INSTALL ON ANOTHER LAPTOP (once, about 15 minutes, needs internet)
  Needs: Windows, an NVIDIA GPU (any RTX), Python 3.13 from python.org
         ("Add python.exe to PATH" ticked), and Git (git-scm.com) or GitHub Desktop.
  1. Accept the GitHub invite to the repo (email or github.com notifications).
  2. In PowerShell:
        git clone https://github.com/kaelxoxo/ml1-cascade-demo.git
     (or on the repo page: Code -> Download ZIP, then extract it)
  3. Open the ml1-cascade-demo folder and double-click START_DEMO.bat.
     The first run downloads PyTorch with CUDA and TabPFN (about 3 GB) into venv\,
     fits XGBoost once (under a minute) and downloads the TabPFN v2 weights (about 100 MB).
  Later starts typically take about a minute once the Python packages, fitted
  XGBoost model, and TabPFN weights are already available locally.

START
  Double-click START_DEMO.bat. Keep the black window open.
  When it prints "Demo running at http://localhost:8765" the browser opens the demo.
  Start-up takes about a minute (dataset, XGBoost, TabPFN warm-up). Start it BEFORE your turn.

  The first run ever also downloads the TabPFN v2 weights (about 100 MB) and fits XGBoost once
  (saved in cache\, so later starts are faster). Internet is only needed for that first run.

START FROM POWERSHELL
  Run these commands from the repository folder:
        .\START_DEMO.bat
        .\START_DEMO.bat --port 8766 --no-browser
  For the second command, wait for the ready message and open http://localhost:8766
  yourself. To force CPU execution for troubleshooting, pass --cpu. A CPU run can
  take substantially longer, especially on a deferred stop.

HOW TO DEMO (about 2 minutes)
  1. Click a stop tagged "hard" (or "Random hard stop") and press Predict.
     - Step 1: XGBoost's probabilities and its margin. Below the orange line (tau) = unsure.
     - Step 2: how the 63,306 training rows score against this stop (0 to 6 points);
       the blue bars are the 10,000 rows TabPFN gets as context.
     - Step 3: TabPFN v2's probabilities (takes roughly 10 to 30 s on the laptop GPU).
     - Answer: M4's prediction, and the stop's actual outcome (correct / not correct).
  2. Tick "Also run the baseline M1" to show TabPFN with a random context on the same stop.
  3. Click an "easy" stop: XGBoost answers at once, TabPFN is skipped. That is why the
     cascade only needs TabPFN for about 10% of the stops.
  4. Optional: change Make/Model or Driver city and predict again (your own stop).

WHAT IS REAL
  Real data (OpenML 42345), real XGBoost, real TabPFN v2 (original Nature checkpoint,
  4 ensemble members), real hierarchical context: the code is imported from
  run_experiment.py (a copy of the experiment script).
  This demo uses fold 1 of a stratified 10-fold split (seed 2026): 63,306 training and
  7,034 test rows. It may not be exactly the same rows as the teammate's Colab run.
  Gate: the 10th percentile of validation margins sets the cutoff. The share of
  test rows deferred can differ from 10%. The server prints the observed share.
  Deferred stops: mean of TabPFN and XGBoost (the output chosen in 8 of 10 folds).

IF SOMETHING GOES WRONG
  - "Model server not reachable" in the page: the black window was closed; start it again.
  - Very slow TabPFN (minutes): the window says no CUDA GPU was found. Plug in the charger,
    set Windows power mode to Best performance, and restart.
  - Port in use: .\START_DEMO.bat --port 8766 from PowerShell.
