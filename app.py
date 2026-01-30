import pandas as pd
import numpy as np
import joblib
from datetime import date, datetime
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

# Try importing pygrowup2 first, fallback to pygrowup
try:
    from pygrowup2 import Calculator
    print("Using pygrowup2 for Z-score calculation.")
except ImportError:
    try:
        from pygrowup import Calculator
        print("Using pygrowup for Z-score calculation.")
    except ImportError:
        print("Error: Neither pygrowup2 nor pygrowup found. Z-score calculation will not be available.")
        Calculator = None # Set to None if neither is found

app = FastAPI()

# Allow frontend origin (Vite dev server)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# --- 1. Load Models and Preprocessing Components ---

# Load best models for each target
try:
    model_bbtb = joblib.load('best_model_deployment_BB_TB.joblib')
    model_bbu = joblib.load('best_model_deployment_BB_U.joblib')
    model_tbu = joblib.load('best_model_deployment_TB_U.joblib')
    print("Successfully loaded all best models.")
except Exception as e:
    raise RuntimeError(f"Error loading models: {e}. Ensure model files are present.")

# Load scaler and mapping dictionaries
try:
    scaler = joblib.load('scaler.joblib')
    map_gizi_bbtb = joblib.load('map_gizi_bbtb.joblib')
    map_gizi_bbu = joblib.load('map_gizi_bbu.joblib')
    map_gizi_tbu = joblib.load('map_gizi_tbu.joblib')
    map_jk = joblib.load('map_jk.joblib')
    print("Successfully loaded scaler and mapping dictionaries.")
except Exception as e:
    raise RuntimeError(f"Error loading preprocessing components: {e}. Ensure joblib files are present.")

# Create reverse mapping for human-readable output
reverse_map_bbtb = {v: k for k, v in map_gizi_bbtb.items()}
reverse_map_bbu = {v: k for k, v in map_gizi_bbu.items()}
reverse_map_tbu = {v: k for k, v in map_gizi_tbu.items()}

# --- 2. Pydantic Input Model ---
class BalitaInput(BaseModel):
    Tgl_Lahir: date = Field(..., description="Tanggal lahir balita (YYYY-MM-DD)")
    Tanggal_Pengukuran: date = Field(..., description="Tanggal pengukuran (YYYY-MM-DD)")
    Jenis_Kelamin_Balita: str = Field(..., description="Jenis kelamin balita (Laki-Laki/Perempuan)")
    Berat: float = Field(..., description="Berat badan saat ini (kg)")
    Tinggi: float = Field(..., description="Tinggi badan saat ini (cm)")
    LiLA: Optional[float] = Field(None, description="Lingkar Lengan Atas (cm), opsional")

    @validator('Jenis_Kelamin_Balita', pre=True)
    def validate_jenis_kelamin_balita(cls, v):
        if v is None or str(v).strip() == '':
            raise ValueError('Jenis_Kelamin_Balita wajib diisi (Laki-Laki/Perempuan).')
        return v


MEDIAN_BB_TB_RATIO = 0.13575

SCALE_COLUMNS = [
    'Berat', 'Tinggi', 'LiLA',
    'Age_Days', 'Age_Months',
    'BB_TB_Ratio', 'Berat_x_Tinggi', 'LiLA_x_Berat',
    'ZS BB/U', 'ZS TB/U', 'ZS BB/TB'
]

MODEL_FEATURES = ['Jenis Kelamin Balita'] + SCALE_COLUMNS

def preprocess_input(data: BalitaInput) -> pd.DataFrame:
    # Convert Pydantic model to DataFrame
    input_df = pd.DataFrame([data.model_dump()])

    # Type conversion for dates
    input_df['Tgl_Lahir'] = pd.to_datetime(input_df['Tgl_Lahir'])
    input_df['Tanggal_Pengukuran'] = pd.to_datetime(input_df['Tanggal_Pengukuran'])

    # --- Feature Engineering (mirroring training notebook) ---

    # Age (days & months)
    input_df['Age_Days'] = (input_df['Tanggal_Pengukuran'] - input_df['Tgl_Lahir']).dt.days
    input_df['Age_Months'] = (input_df['Age_Days'] / 30.4375).round(2)
    input_df.loc[input_df['Age_Days'] < 0, ['Age_Days', 'Age_Months']] = np.nan

    # Map Jenis Kelamin (JK) and create 'sex' for pygrowup
    def _normalize_gender(val):
        if pd.isna(val):
            return None
        s = str(val).strip().lower()
        if s in ['l', 'laki-laki', 'laki laki', 'laki', 'Laki-Laki']:
            return 'L'
        if s in ['p', 'perempuan', 'wanita', 'Perempuan']:
            return 'P'
        return str(val).strip()

    def _map_gender_to_jk(val):
        if val is None:
            return np.nan
        # Direct match
        if val in map_jk:
            return map_jk[val]
        # Try normalized L/P
        norm = _normalize_gender(val)
        if norm in map_jk:
            return map_jk[norm]
        # Try common Indonesian labels
        label_map = {'Laki-Laki': 'L', 'Laki laki': 'L', 'Perempuan': 'P'}
        if val in label_map and label_map[val] in map_jk:
            return map_jk[label_map[val]]
        # Try case-insensitive matching against map_jk keys
        lower_keys = {str(k).strip().lower(): k for k in map_jk.keys()}
        val_lower = str(val).strip().lower()
        if val_lower in lower_keys:
            return map_jk[lower_keys[val_lower]]
        return np.nan

    input_df['JK'] = input_df['Jenis_Kelamin_Balita'].apply(_map_gender_to_jk)
    # Fallback jika map_jk tidak cocok dengan nilai yang masuk
    if input_df['JK'].isna().any():
        normalized = input_df['Jenis_Kelamin_Balita'].apply(_normalize_gender)
        input_df['JK'] = normalized.map({'L': 1, 'P': 0})
    input_df['sex'] = input_df['JK'].map({1: 'M', 0: 'F'})

    # Simpan fitur sesuai nama saat training
    input_df['Jenis Kelamin Balita'] = input_df['JK']

    if input_df['JK'].isna().any():
        bad_value = input_df['Jenis_Kelamin_Balita'].iloc[0]
        raise ValueError(f'Jenis_Kelamin_Balita tidak valid: "{bad_value}". Gunakan Laki-Laki atau Perempuan.')

    # Ratios & interactions
    input_df['BB_TB_Ratio'] = input_df['Berat'] / input_df['Tinggi'].replace(0, np.nan)
    input_df['Berat_x_Tinggi'] = input_df['Berat'] * input_df['Tinggi']
    input_df['LiLA_x_Berat'] = input_df['LiLA'] * input_df['Berat'] if 'LiLA' in input_df.columns else np.nan

    # WHO Z-Score with pygrowup
    if Calculator:
        calc = Calculator()
        def _safe_zscores_api(row):
            if pd.isna(row.get('Age_Months')) or pd.isna(row.get('Berat')) or pd.isna(row.get('Tinggi')) or pd.isna(row.get('sex')):
                return pd.Series([np.nan, np.nan, np.nan])
            try:
                # pygrowup expects sex as 'M' or 'F', weight in kg, height in cm, age in months
                z_wfa = calc.wfa(row['Berat'], row['Age_Months'], row['sex'])
                z_lhfa = calc.lhfa(row['Tinggi'], row['Age_Months'], row['sex'])
                z_wfl = calc.wfl(row['Berat'], row['Age_Months'], row['sex'], row['Tinggi'])
                return pd.Series([z_wfa, z_lhfa, z_wfl])
            except Exception:
                return pd.Series([np.nan, np.nan, np.nan])
        
        # Apply _safe_zscores_api row-wise if all necessary columns exist
        if all(col in input_df.columns for col in ['Age_Months', 'Berat', 'Tinggi', 'sex']):
            input_df[['ZS BB/U', 'ZS TB/U', 'ZS BB/TB']] = input_df.apply(_safe_zscores_api, axis=1)
        else:
            input_df[['ZS BB/U', 'ZS TB/U', 'ZS BB/TB']] = np.nan # Default to nan if essential cols missing
    else:
        input_df[['ZS BB/U', 'ZS TB/U', 'ZS BB/TB']] = np.nan # Default to nan if pygrowup is not available

    # Handle inf/NaN from division and LiLA (LiLA itself can be NaN from input)
    input_df = input_df.replace([np.inf, -np.inf], np.nan).infer_objects(copy=False)
    
    # Impute missing values for 'LiLA_x_Berat' if LiLA was None
    input_df['LiLA_x_Berat'] = input_df['LiLA_x_Berat'].fillna(0) # or a more appropriate median if available

    # Impute BB_TB_Ratio using pre-calculated median
    input_df['BB_TB_Ratio'] = input_df['BB_TB_Ratio'].fillna(MEDIAN_BB_TB_RATIO)

    # Pastikan semua kolom fitur tersedia dan imputasi NaN dengan 0 (fallback)
    for col in SCALE_COLUMNS:
        if col not in input_df.columns:
            input_df[col] = np.nan
    input_df[SCALE_COLUMNS] = input_df[SCALE_COLUMNS].fillna(0.0)

    # Scale numerical features
    scaled_features = scaler.transform(input_df[SCALE_COLUMNS])
    scaled_df = pd.DataFrame(scaled_features, columns=SCALE_COLUMNS)

    final_df = scaled_df.copy()
    final_df['Jenis Kelamin Balita'] = input_df['Jenis Kelamin Balita'].values[0] # Assuming single row input

    final_df = final_df[MODEL_FEATURES]
    return final_df

# --- 4. Prediction Endpoint ---

@app.post("/predict")
async def predict(data: BalitaInput):
    try:
        processed_input = preprocess_input(data)
        
        # Prediksi untuk BB/TB
        prediction_bbtb = int(model_bbtb.predict(processed_input)[0])
        status_bbtb = reverse_map_bbtb.get(prediction_bbtb, "Unknown")
        
        # Prediksi untuk BB/U
        prediction_bbu = int(model_bbu.predict(processed_input)[0])
        status_bbu = reverse_map_bbu.get(prediction_bbu, "Unknown")
        
        # Prediksi untuk TB/U
        prediction_tbu = int(model_tbu.predict(processed_input)[0])
        status_tbu = reverse_map_tbu.get(prediction_tbu, "Unknown")
        
        return {
            "BB/TB": status_bbtb,
            "BB/U": status_bbu,
            "TB/U": status_tbu
        }
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
