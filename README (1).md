# Fault Prediction for Production Robotics: Early Warning of UR3 Protective Stops

**MA0218 Introduction to Data Science & AI, NTU (group mini-project, Nov 2026)**

A UR3 collaborative robot stops automatically when something goes wrong, such as unexpected force or contact. Each stop halts production and someone has to check and restart the robot. This project asks: **can we warn a few seconds before a stop happens, using the robot's own sensor readings?**

## Result

A Random Forest warns before **78% of separate stops, 3 seconds ahead**, with far fewer false alarms than a decision tree:

| | Decision Tree | Random Forest |
|---|---|---|
| F1 | 0.30 | **0.43** |
| False-alarm rate (normal readings flagged) | 11.3% | **4.5%** |
| PR-AUC (random guessing = 0.08) | 0.18 | **0.37** |
| Alarms that are real (precision) | 23% | **44%** |

Warnings work 3 s ahead but not 10 s ahead (no better than random), and each warning shows which joint to check.

## Data

[UR3 CobotOps dataset](https://doi.org/10.24432/C5J891), UCI Machine Learning Repository (Tyrovolas, Aliev, Antonelli & Stylios, 2024)

- 7,409 readings from 19 sensors (joint currents, temperatures, speeds and tool current), about 1 per second
- 240 production cycles, 108 protective stops, recorded over one day

## Method

1. **Clean the data:** remove rows with no label and readings taken while the robot was already stopped (the goal is the lead-up to a stop).
2. **Split by time:** the earlier 70% of readings for training and the later 30% for testing, so the model never learns from the future.
3. **Build features:** for each sensor, 4 numbers from the past 5 seconds of the same cycle, giving 82 inputs per reading.
4. **Label:** will a stop start in the next 3, 5 or 10 seconds?
5. **Train and compare:** Decision Tree, Random Forest, Gradient Boosting, Local Outlier Factor and SMOTE variants, tuned with 5-fold cross-validation on training data only.
6. **Evaluate fairly:** accuracy is misleading because 92% of readings have no stop coming, so models are judged on recall, false-alarm rate, precision, F1 and PR-AUC, and must beat random alarms fired just as often.
7. **Explain:** SHAP values show which sensors pushed each warning up.

## Key findings

- **Decision Tree:** warned before 23 of 27 test stops, but only 66 of its 284 alarms were real (about 2 in 10).
- **LOF (anomaly detection):** no better than random alarms. Stops are not simply "unusual" readings.
- **Random Forest:** best on both F1 and PR-AUC. Switching from tree to forest gained far more (+0.14 PR-AUC) than hyperparameter tuning (0.03 or less).
- **SMOTE:** made the decision tree worse on every measure; class weights handled the rare stops better.

## Limitations and improvements

| Limitation | Improvement |
|---|---|
| One robot, one day, 108 stops | More days and more robots |
| Many false alarms are normal readings that look like stops | Add force/torque sensors |
| About 1 reading per second | Log faster |
| No recorded stop causes | Log why each stop happens |
| 10 s ahead is no better than chance | Accept short lead times |

## Files

- `UR3_Protective_Stop_Prediction.ipynb`: full analysis; every number and chart in the presentation comes from it
- `UR3_presentation.pdf`: presentation slides

## How to run

1. Download `dataset_02052023.xlsx` from the [UCI dataset page](https://doi.org/10.24432/C5J891) and put it in the same folder as the notebook.
2. Install: `pandas numpy scikit-learn imbalanced-learn shap matplotlib seaborn openpyxl`
3. Run all cells (about 20 minutes).

## Team

| Member | Responsible for |
|---|---|
| Brandon | Problem definition, data cleaning and basic analysis of the 19 sensors and 108 stops |
| Dean | Designed the 82 inputs and the 3/5/10 s labels; set the evaluation metrics |
| **Chong Zi Hin** (team lead) | Built and tuned the Decision Tree, LOF and Random Forest models, tested SMOTE, ran the comparison of all models |
| Eugene | Evaluated warning lead times, explained warnings with SHAP, summarised limitations |
| Everyone | Conclusion, slides, rehearsal |

## References

- Tyrovolas, M., Aliev, K., Antonelli, D., & Stylios, C. (2024). UR3 CobotOps [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5J891
- Pedregosa et al. (2011). Scikit-learn: Machine learning in Python. JMLR 12.
- Lemaître et al. (2017). Imbalanced-learn. JMLR 18.
- Lundberg, S. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS.
