PARKINSON'S REAL-TIME SCREENING - MODIFIED ORIGINAL PROGRAM

This keeps your original interactive patient questionnaire and immediate prediction.
It automatically downloads the matching tabular CSV, checks its columns, splits
80/20, trains Random Forest, tests it, prints metrics, then starts the questionnaire.

RUN ON WINDOWS:
1. Extract this ZIP.
2. Double-click RUN_ME.bat.
3. Wait for dataset download and model training.
4. Answer the same interactive questions; result appears immediately.

Dataset source CSV is from a public GitHub repository associated with the Kaggle
Parkinson's Disease Dataset Analysis. Its repository description states it is
fictional/synthetic, not real patient data. Do not use this for medical diagnosis.

Outputs: outputs/model_metrics.json, outputs/test_predictions.csv,
outputs/parkinsons_screening_model.joblib
