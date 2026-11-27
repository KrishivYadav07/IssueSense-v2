
# IssueSense
### ML-Powered GitHub Issue Classification and Auto-Triage

## Team
- Krishiv Yadav
- Humangi Sevda

## Project Overview
IssueSense is a machine learning system that classifies GitHub issues
into Bug, Documentation, and Feature Request categories.

It uses issue titles and descriptions to predict the category,
estimate prediction confidence, and flag uncertain predictions
for human review.

## Dataset
- Source: scikit-learn/scikit-learn GitHub repository
- Raw issues collected: 221
- Usable labeled examples: 120
- Categories: Bug, Documentation, Feature Request

## Technologies
- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Google Colab
- GitHub REST API

## Machine Learning Method
1. Collect GitHub issues.
2. Clean and inspect the dataset.
3. Map GitHub labels into three categories.
4. Combine issue titles and descriptions.
5. Extract text features using TF-IDF.
6. Train a Logistic Regression classifier.
7. Evaluate using accuracy, precision, recall and F1-score.

## Evaluation Results
- Holdout test accuracy: 91.67%
- Holdout macro F1-score: 0.895
- 5-fold cross-validation accuracy: 90.83%
- 5-fold cross-validation macro F1-score: 0.878

## Human Review
Predictions with confidence below 60% are flagged for human review.
This threshold is experimental and prediction probabilities
are not calibrated confidence guarantees.

## Limitations
- The current dataset contains only 120 usable labeled examples.
- The model supports three categories, not four.
- Feature requests are underrepresented.
- Further data collection and testing are required before
  real-world automatic labeling.

## Current Status
Working machine learning prototype with saved model,
prediction functionality, evaluation results and human-review flag.
