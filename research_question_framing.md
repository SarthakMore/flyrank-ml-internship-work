# Capstone Research Question Framing (ML Engineer in Healthcare)

## 1. Provisional Lane Selection
- **Chosen Lane:** Prediction (Binary Time-Series Classification)
- *(Note: This is provisional and may be refined or changed by the end of Week 4.)*

## 2. The Search / Discoverability Question
> *"To what extent can we use the last 6 hours of streaming physiological data (heart rate, BP, SpO2, temperature, and lab values) to predict the onset of Sepsis-3 clinical criteria within the next 3 hours for adult ICU patients?"*

## 3. Unit of Analysis
One sliding 6-hour observation window for a single patient admission episode. (The window slides every 15 minutes to enable real-time scoring).

## 4. Output (What the model produces)
A calibrated probability score between 0.0 and 1.0 representing the estimated risk of imminent septic shock.

## 5. Decision & Action (Who does what, and when?)
- **Decision:** Whether to escalate the patient to the hospital's Rapid Response Team (RRT) for early intervention.
- **Action:** If the probability exceeds a dynamic threshold (e.g., >0.75), the ML inference engine publishes a payload via MQTT/HL7 FHIR to the EMR system. This triggers a **silent alarm** on the charge nurse's handheld device, displaying the probability score along with the top 3 contributing vital signs (via SHAP explainability), prompting a bedside clinical assessment within 10 minutes. The optimal threshold will be determined by minimizing the total cost function, explicitly weighing the $150 false-positive cost against the $50,000 false-negative cost using a custom cost-sensitive grid search during validation.

## 6. Cost of a Wrong Recommendation (Risk)
- **False Positive (Alerting on a stable patient):** Contributes to "alarm fatigue." Over a 24-hour shift, excessive false alarms desensitize the nursing staff, causing them to ignore or delay response to *real* events. Estimated cost: eroded clinical trust and wasted nursing triage time (~$150 in staffing waste).
- **False Negative (Missing an impending sepsis case):** The patient deteriorates into severe septic shock requiring ICU transfer and vasopressors. This delays antibiotic administration by >3 hours, increasing mortality risk by ~8% and potentially costing the hospital up to $50,000 in uncompensated extended ICU stays and CMS financial penalties for Hospital-Acquired Conditions.

## 7. Why Data/ML is Helpful (And Why This Is NOT Just "Train a Model")
This is fundamentally an **ML Engineering systems problem**, not a Kaggle tabular classification exercise:

- **Irregular Time-Series Engineering:** Vital signs are not recorded at fixed intervals. We cannot simply drop rows; we must implement specialized aggregation strategies (e.g., Last Observation Carried Forward, time-weighted averages, or using a Neural ODE/GRU with timestamp embeddings) to handle the messy, sparse clinical data stream.
- **Inference Latency & Edge Constraints:** HIPAA and hospital network security prohibit sending patient data to the public cloud. The model must be containerized (via Docker) and deployed on an on-premise edge gateway that scores a new window every 15 minutes, all while consuming under **200ms of inference time** to avoid blocking the EMR update thread. This forces us to optimize the model (using XGBoost with depth pruning, or quantizing a PyTorch model to ONNX/Intel OpenVINO).
- **Concept Drift (Seasonality):** The baseline vitals for ICU patients change drastically between flu season (high inflammation) and summer (post-surgical recovery). We must implement a **continuous monitoring system** (MLflow + Evidently AI) to track feature drift and trigger automated model retraining every 2 weeks using newly labeled admission data, without manual intervention.
- **Explainability as a Regulatory Requirement:** Clinicians require high precision and clear rationales. We must attach a SHAP or LIME explainer to the inference pipeline to output *why* the patient is flagged (e.g., "Risk increased due to dropping mean arterial pressure and rising lactate"). This isn't optional—it's mandatory for clinical adoption.

## 8. Cautious Language & Limitations (Pass-Bar Requirement)
- This initial framing assumes that the ICU's electronic health record (EHR) charting cadence is consistent across shifts, which will be verified during EDA (we expect significant missingness on weekends).
- The model's predictions are strictly **decision-support tools**, not autonomous diagnostic devices. The final clinical intervention is always at the discretion of the attending physician or nurse.
- We explicitly recognize that correlation does not equal causation; the model may latch onto confounders like "time since admission" rather than true physiological decompensation. We will analyze calibration curves (Brier scores) to ensure probabilities represent genuine risk, not just data artifacts.
- **External Validity:** This model is trained exclusively on adult ICU data from a single hospital system. We will avoid claiming generalizability to pediatric ICUs, emergency rooms, or outpatient settings.
- All performance metrics (AUROC, AUPRC, and specifically **Recall@Fixed-Precision**) will be reported with bootstrapped 95% confidence intervals to reflect the inherent uncertainty in small, rare-event datasets.
