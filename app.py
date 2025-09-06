# from fastapi import FastAPI, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel, Field
# import pandas as pd
# import joblib
# import os
# from typing import List, Optional, Any, Dict

# app = FastAPI(title="Student Grade Prediction API")

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # restrict in production
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# MODEL_PATH = os.getenv("MODEL_PATH", "best_student_grade_model.pkl")
# try:
#     model = joblib.load(MODEL_PATH)
# except Exception as e:
#     raise RuntimeError(f"Failed to load model: {e}")

# CLASS_LABELS = list(model.named_steps["classifier"].classes_)

# EXPECTED_COLUMNS = [
#     "Gender", "Age", "Department", "Attendance (%)", "Midterm_Score",
#     "Final_Score", "Assignments_Avg", "Quizzes_Avg", "Participation_Score",
#     "Projects_Score", "Study_Hours_per_Week", "Extracurricular_Activities",
#     "Internet_Access_at_Home", "Parent_Education_Level",
#     "Family_Income_Level", "Stress_Level (1-10)", "Sleep_Hours_per_Night"
# ]

# class StudentFeatures(BaseModel):
#     Gender: Optional[str]
#     Age: Optional[float]
#     Department: Optional[str]
#     Attendance: Optional[float] = Field(None, alias="Attendance (%)")
#     Midterm_Score: Optional[float]
#     Final_Score: Optional[float]
#     Assignments_Avg: Optional[float]
#     Quizzes_Avg: Optional[float]
#     Participation_Score: Optional[float]
#     Projects_Score: Optional[float]
#     Study_Hours_per_Week: Optional[float]
#     Extracurricular_Activities: Optional[str]
#     Internet_Access_at_Home: Optional[str]
#     Parent_Education_Level: Optional[str]
#     Family_Income_Level: Optional[str]
#     Stress_Level: Optional[float] = Field(None, alias="Stress_Level (1-10)")
#     Sleep_Hours_per_Night: Optional[float]

#     class Config:
#         allow_population_by_field_name = True

# class PredictRequest(BaseModel):
#     data: StudentFeatures

# class PredictResponse(BaseModel):
#     predicted_grade: str
#     probabilities: Optional[Dict[str, float]]

# def row_to_df(features: StudentFeatures) -> pd.DataFrame:
#     raw = features.dict(by_alias=True)
#     return pd.DataFrame([{col: raw.get(col, None) for col in EXPECTED_COLUMNS}])

# def format_proba(probs) -> Dict[str, float]:
#     return {label: float(p) for label, p in zip(CLASS_LABELS, probs)}

# def compute_shap(df: pd.DataFrame):
#     """Compute SHAP values using the trained model."""
#     # Use TreeExplainer if RandomForest/GradientBoosting/XGBoost
#     try:
#         explainer = shap.TreeExplainer(model.named_steps["classifier"])
#         shap_values = explainer.shap_values(model.named_steps["preprocessor"].transform(df))
#         # For multiclass, shap_values is a list
#         if isinstance(shap_values, list):
#             # Take the max predicted class for each row
#             max_idx = model.predict(df)
#             shap_dicts = []
#             for i, row_class in enumerate(max_idx):
#                 class_idx = list(CLASS_LABELS).index(row_class)
#                 shap_dicts.append(dict(zip(EXPECTED_COLUMNS, shap_values[class_idx][i])))
#             return shap_dicts
#         else:
#             return [dict(zip(EXPECTED_COLUMNS, sv)) for sv in shap_values]
#     except Exception as e:
#         print("SHAP computation failed:", e)
#         return [{}] * len(df)

# @app.get("/health")
# def health():
#     return {"status": "healthy", "classes": CLASS_LABELS}

# @app.post("/predict", response_model=PredictResponse)
# def predict(req: PredictRequest):
#     try:
#         df = row_to_df(req.data)
#         pred = model.predict(df)[0]
#         proba = None
#         if hasattr(model.named_steps["classifier"], "predict_proba"):
#             proba = format_proba(model.predict_proba(df)[0])
#         return PredictResponse(predicted_grade=pred, probabilities=proba)
#     except Exception as e:
#         raise HTTPException(status_code=400, detail=f"Prediction error: {e}")

# @app.post("/predict-batch", response_model=List[PredictResponse])
# def predict_batch(req: List[StudentFeatures]):
#     try:
#         frames = [row_to_df(item) for item in req]
#         df = pd.concat(frames, ignore_index=True)
#         preds = model.predict(df)
#         responses = []
#         has_proba = hasattr(model.named_steps["classifier"], "predict_proba")
#         probs = model.predict_proba(df) if has_proba else [None] * len(preds)
#         for p, prob in zip(preds, probs):
#             resp = {"predicted_grade": p}
#             if prob is not None:
#                 resp["probabilities"] = format_proba(prob)
#             responses.append(resp)
#         return responses
#     except Exception as e:
#         raise HTTPException(status_code=400, detail=f"Batch prediction error: {e}")

# @app.post("/explain")
# def explain(req: List[StudentFeatures]):
#     try:
#         frames = [row_to_df(item) for item in req]
#         df = pd.concat(frames, ignore_index=True)
#         shap_vals = compute_shap(df)
#         preds = model.predict(df)
#         responses = []
#         for i, pred in enumerate(preds):
#             responses.append({
#                 "predicted_grade": pred,
#                 "shap": shap_vals[i]
#             })
#         return responses
#     except Exception as e:
#         raise HTTPException(status_code=400, detail=f"SHAP explanation error: {e}")




# from fastapi import FastAPI, HTTPException
# from fastapi.middleware.cors import CORSMiddleware
# from pydantic import BaseModel, Field
# import pandas as pd
# import joblib
# import shap
# import os
# from typing import List, Optional, Dict

# # ================================================================
# # STEP 1: FastAPI App Setup
# # ================================================================
# app = FastAPI(title="Student Grade Prediction API")

# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # TODO: restrict in production
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # ================================================================
# # STEP 2: Load Model
# # ================================================================
# MODEL_PATH = os.getenv("MODEL_PATH", "best_student_grade_model.pkl")
# try:
#     model = joblib.load(MODEL_PATH)
# except Exception as e:
#     raise RuntimeError(f"Failed to load model: {e}")

# CLASS_LABELS = list(model.named_steps["classifier"].classes_)

# # Expected columns (must match training schema)
# EXPECTED_COLUMNS = [
#     "Gender", "Age", "Department", "Family_Income_Level", "Parent_Education_Level",
#     "Study_Hours_per_Week", "Sleep_Hours_per_Night", "Stress_Level (1-10)",
#     "Extracurricular_Activities", "Internet_Access_at_Home",
#     "Attendance (%)", "Midterm_Score", "Final_Score",
#     "Assignments_Avg", "Quizzes_Avg", "Participation_Score",
#     "Projects_Score", "Absences"
# ]

# # ================================================================
# # STEP 3: Request/Response Models
# # ================================================================
# class StudentFeatures(BaseModel):
#     Gender: Optional[str]
#     Age: Optional[float]
#     Department: Optional[str]
#     Family_Income_Level: Optional[str]
#     Parent_Education_Level: Optional[str]
#     Study_Hours_per_Week: Optional[float]
#     Sleep_Hours_per_Night: Optional[float]
#     Stress_Level: Optional[float] = Field(None, alias="Stress_Level (1-10)")
#     Extracurricular_Activities: Optional[str]
#     Internet_Access_at_Home: Optional[str]
#     Attendance: Optional[float] = Field(None, alias="Attendance (%)")
#     Midterm_Score: Optional[float]
#     Final_Score: Optional[float]
#     Assignments_Avg: Optional[float]
#     Quizzes_Avg: Optional[float]
#     Participation_Score: Optional[float]
#     Projects_Score: Optional[float]
#     Absences: Optional[float]

#     class Config:
#         allow_population_by_field_name = True

# class PredictRequest(BaseModel):
#     data: StudentFeatures

# class PredictResponse(BaseModel):
#     predicted_grade: str
#     probabilities: Optional[Dict[str, float]]

# # ================================================================
# # STEP 4: Utility Functions
# # ================================================================
# def row_to_df(features: StudentFeatures) -> pd.DataFrame:
#     raw = features.dict(by_alias=True)
#     return pd.DataFrame([{col: raw.get(col, None) for col in EXPECTED_COLUMNS}])

# def format_proba(probs) -> Dict[str, float]:
#     return {label: float(p) for label, p in zip(CLASS_LABELS, probs)}

# def compute_shap(df: pd.DataFrame, top_n: int = 5):
#     """Compute SHAP values using the full pipeline and return top features."""
#     try:
#         explainer = shap.Explainer(model, df)   # full pipeline
#         shap_values = explainer(df)

#         results = []
#         for i in range(len(df)):
#             row_values = shap_values[i].values
#             row_features = shap_values.feature_names

#             # Pair feature importance with values
#             shap_dict = dict(zip(row_features, row_values))

#             # Select top N absolute contributions
#             top_features = sorted(
#                 shap_dict.items(),
#                 key=lambda x: abs(x[1]),
#                 reverse=True
#             )[:top_n]

#             results.append(dict(top_features))
#         return results
#     except Exception as e:
#         print("⚠️ SHAP computation failed:", e)
#         return [{}] * len(df)

# # ================================================================
# # STEP 5: Endpoints
# # ================================================================
# @app.get("/health")
# def health():
#     return {"status": "healthy", "classes": CLASS_LABELS}

# @app.post("/predict", response_model=PredictResponse)
# def predict(req: PredictRequest):
#     try:
#         df = row_to_df(req.data)
#         pred = model.predict(df)[0]
#         proba = None
#         if hasattr(model.named_steps["classifier"], "predict_proba"):
#             proba = format_proba(model.predict_proba(df)[0])
#         return PredictResponse(predicted_grade=pred, probabilities=proba)
#     except Exception as e:
#         raise HTTPException(status_code=400, detail=f"Prediction error: {e}")

# @app.post("/predict-batch", response_model=List[PredictResponse])
# def predict_batch(req: List[StudentFeatures]):
#     try:
#         frames = [row_to_df(item) for item in req]
#         df = pd.concat(frames, ignore_index=True)
#         preds = model.predict(df)

#         has_proba = hasattr(model.named_steps["classifier"], "predict_proba")
#         probs = model.predict_proba(df) if has_proba else [None] * len(preds)

#         responses = []
#         for p, prob in zip(preds, probs):
#             resp = {"predicted_grade": p}
#             if prob is not None:
#                 resp["probabilities"] = format_proba(prob)
#             responses.append(resp)
#         return responses
#     except Exception as e:
#         raise HTTPException(status_code=400, detail=f"Batch prediction error: {e}")

# @app.post("/explain")
# def explain(req: List[StudentFeatures]):
#     try:
#         frames = [row_to_df(item) for item in req]
#         df = pd.concat(frames, ignore_index=True)
#         shap_vals = compute_shap(df, top_n=5)
#         preds = model.predict(df)

#         responses = []
#         for i, pred in enumerate(preds):
#             responses.append({
#                 "predicted_grade": pred,
#                 "shap": shap_vals[i]
#             })
#         return responses
#     except Exception as e:
#         raise HTTPException(status_code=400, detail=f"SHAP explanation error: {e}")





from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import joblib
import shap
import os
import numpy as np
from typing import List, Optional, Dict

# ================================================================
# STEP 1: FastAPI App Setup
# ================================================================
app = FastAPI(title="Student Grade Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: restrict in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================================================================
# STEP 2: Load Model
# ================================================================
MODEL_PATH = os.getenv("MODEL_PATH", "best_student_grade_model.pkl")
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load model: {e}")

CLASS_LABELS = list(model.named_steps["classifier"].classes_)

# Extract preprocessor and classifier for SHAP
preprocessor = model.named_steps.get("preprocessor", None)
classifier = model.named_steps["classifier"]

# Expected columns (must match training schema)
EXPECTED_COLUMNS = [
    "Gender", "Age", "Department", "Family_Income_Level", "Parent_Education_Level",
    "Study_Hours_per_Week", "Sleep_Hours_per_Night", "Stress_Level (1-10)",
    "Extracurricular_Activities", "Internet_Access_at_Home",
    "Attendance (%)", "Midterm_Score", "Final_Score",
    "Assignments_Avg", "Quizzes_Avg", "Participation_Score",
    "Projects_Score", "Absences"
]

# ================================================================
# STEP 3: Request/Response Models
# ================================================================
class StudentFeatures(BaseModel):
    Gender: Optional[str]
    Age: Optional[float]
    Department: Optional[str]
    Family_Income_Level: Optional[str]
    Parent_Education_Level: Optional[str]
    Study_Hours_per_Week: Optional[float]
    Sleep_Hours_per_Night: Optional[float]
    Stress_Level: Optional[float] = Field(None, alias="Stress_Level (1-10)")
    Extracurricular_Activities: Optional[str]
    Internet_Access_at_Home: Optional[str]
    Attendance: Optional[float] = Field(None, alias="Attendance (%)")
    Midterm_Score: Optional[float]
    Final_Score: Optional[float]
    Assignments_Avg: Optional[float]
    Quizzes_Avg: Optional[float]
    Participation_Score: Optional[float]
    Projects_Score: Optional[float]
    Absences: Optional[float]

    class Config:
        allow_population_by_field_name = True

class PredictRequest(BaseModel):
    data: StudentFeatures

class PredictResponse(BaseModel):
    predicted_grade: str
    probabilities: Optional[Dict[str, float]]

# ================================================================
# STEP 4: Utility Functions
# ================================================================
def row_to_df(features: StudentFeatures) -> pd.DataFrame:
    raw = features.dict(by_alias=True)
    return pd.DataFrame([{col: raw.get(col, None) for col in EXPECTED_COLUMNS}])

def format_proba(probs) -> Dict[str, float]:
    return {label: float(p) for label, p in zip(CLASS_LABELS, probs)}


def compute_shap(df: pd.DataFrame, top_n: int = 5): 
    """
    Compute SHAP values for RandomForestClassifier inside a pipeline.
    Works for single-row or batch input and avoids ambiguous boolean checks.
    """
    try:
        # Preprocess input features
        if preprocessor is not None:
            X_transformed = preprocessor.transform(df)
        else:
            X_transformed = df.values

        feature_names = df.columns.tolist()

        # Use TreeExplainer only on the classifier
        explainer = shap.TreeExplainer(classifier)
        shap_values_all = explainer.shap_values(X_transformed)

        results = []
        for i in range(len(df)):
            # Extract row safely (handle sparse or dense)
            row = X_transformed[i]
            if hasattr(row, "toarray"):  # sparse matrix row
                row = row.toarray().ravel()
            else:
                row = np.array(row).ravel()

            # Predict class for this row
            pred_class = classifier.predict(row.reshape(1, -1))[0]
            class_idx = list(classifier.classes_).index(pred_class)

            # Select correct SHAP array
            if isinstance(shap_values_all, list):  # multiclass
                row_shap = shap_values_all[class_idx][i].ravel()
            else:  # binary
                row_shap = shap_values_all[i].ravel()

            # Map features to values
            shap_dict = dict(zip(feature_names, row_shap))

            # Pick top-N features by absolute contribution
            top_features = dict(
                sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n]
            )
            results.append(top_features)

        return results

    except Exception as e:
        print("⚠️ SHAP computation failed:", e)
        return [{}] * len(df)



# ================================================================
# STEP 5: Endpoints
# ================================================================
@app.get("/health")
def health():
    return {"status": "healthy", "classes": CLASS_LABELS}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        df = row_to_df(req.data)
        pred = model.predict(df)[0]
        proba = None
        if hasattr(classifier, "predict_proba"):
            proba = format_proba(model.predict_proba(df)[0])
        return PredictResponse(predicted_grade=pred, probabilities=proba)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {e}")

@app.post("/predict-batch", response_model=List[PredictResponse])
def predict_batch(req: List[StudentFeatures]):
    try:
        frames = [row_to_df(item) for item in req]
        df = pd.concat(frames, ignore_index=True)
        preds = model.predict(df)

        has_proba = hasattr(classifier, "predict_proba")
        probs = model.predict_proba(df) if has_proba else [None] * len(preds)

        responses = []
        for p, prob in zip(preds, probs):
            resp = {"predicted_grade": p}
            if prob is not None:
                resp["probabilities"] = format_proba(prob)
            responses.append(resp)
        return responses
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Batch prediction error: {e}")


@app.post("/explain")
def explain(req: List[StudentFeatures]):
    try:
        frames = [row_to_df(item) for item in req]
        df = pd.concat(frames, ignore_index=True)

        shap_vals = compute_shap(df, top_n=5)
        preds = model.predict(df)

        responses = []
        for i, pred in enumerate(preds):
            responses.append({
                "predicted_grade": pred,
                "shap": shap_vals[i]
            })
        return responses
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"SHAP explanation error: {e}")

