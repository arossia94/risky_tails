# Golden forecasts

Reference VaR/ES forecasts used by `tests/test_golden.py` to prove that performance changes leave the
output unchanged, bit for bit. They were written by `benchmarks/make_golden.py` at commit `ae9bfdf`;
the configuration and library versions are in `manifest.json`.

These files are derived from TroveLedger (`Traders-Lab/TroveLedger` on Hugging Face; Yahoo Finance data
via yfinance), licensed under CC BY-NC-SA 4.0. They are distributed under the same license:
non-commercial use only, with attribution, and any derivative must be shared alike.
