# Results

Everything in this folder was produced by running the system. Regenerate it all
with:

```bash
cd backend
python dataset_generator.py   # dataset_summary.md
python train_models.py        # metrics.*, training_report.md, confusion matrices
python app.py                 # (leave running)
python run_tests.py           # test_execution.md
python xai_artifacts.py       # xai_results.md, xai/
```

| File | Fills |
|---|---|
| `dataset_summary.md` | Thesis Sec. 7.2, 8.1, Appendix Q |
| `training_report.md` | Thesis Sec. 6.1–6.3, 7.4, 8.2, Appendix C |
| `metrics.md` | Thesis Table 8.1, Appendix N; Paper Table VIII |
| `metrics.json` | Machine-readable form of the above |
| `confusion_matrix_{rf,xgboost,lstm}.png` / `.csv` | Thesis Appendix M |
| `test_execution.md` | Thesis Tables 7.2, 7.3, 7.5, Appendix K |
| `frontend_tests.md` | Thesis Table 7.4 (UT-01 … UT-10) |
| `xai_results.md` | Thesis Sec. 8.9, 8.10, Tables 8.3, 8.4 |
| `xai/` | Thesis Appendix H (SHAP), Appendix I (LIME) |
| `screenshots/` | Thesis Sec. 6.20, 8.6–8.12, Appendix L |

See `../THESIS_VALUES.md` for the section-by-section index.
