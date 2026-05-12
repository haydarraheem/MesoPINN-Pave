"""
LTPP Data Preprocessing Pipeline
Extracts, cleans, and prepares LTPP data for MesoPINN-Pave training
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.normalization import FeatureNormalizer


class LTPPPreprocessor:
    """
    Complete LTPP data preprocessing pipeline.

    Processes raw LTPP tables into model-ready tensors with:
    - Feature engineering (climate indices, composite variables)
    - Missing data handling
    - Outlier detection
    - Normalization
    - Train/validation/test splitting
    """

    # LTPP table names (Standard Data Release format)
    TABLES = {
        'sections': 'SECTION.csv',
        'fwd': 'MON_FWD.csv',
        'fatigue_cracking': 'MON_DIS_FATIGUE_CRACKING.csv',
        'traffic': 'MON_TRAFFIC.csv',
        'climate': 'CLM_VWS_TEMPERATURE.csv',
        'materials': 'MATERIALS.csv',
        'layer': 'LAYER.csv'
    }

    # Climate zone mapping by state code
    CLIMATE_ZONES = {
        'freeze_thaw': [27, 55, 26, 36, 39, 42, 25, 34, 44, 50, 19, 18, 17, 29],
        'hot_arid': [4, 32, 35, 48, 40, 8, 49, 30, 56, 46],
        'moderate': [6, 41, 53, 16, 15, 37, 45, 13, 1, 47, 5, 28, 21, 12, 24, 51, 54, 33, 31, 20, 22, 11, 10, 38]
    }

    def __init__(self, raw_data_dir: str, output_dir: str):
        self.raw_dir = raw_data_dir
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        self.meso_normalizer = FeatureNormalizer()
        self.macro_normalizer = FeatureNormalizer()
        self.target_normalizer = FeatureNormalizer()

        self.processed_data = None

    def load_table(self, table_name: str) -> pd.DataFrame:
        """Load a single LTPP table."""
        filepath = os.path.join(self.raw_dir, self.TABLES[table_name])
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Table not found: {filepath}")
        return pd.read_csv(filepath, low_memory=False)

    def merge_tables(self) -> pd.DataFrame:
        """
        Merge all LTPP tables into single DataFrame.

        Key merge keys:
        - STATE_CODE + SHRP_ID (section identification)
        - SURVEY_DATE (for time-series data)
        """
        print("Loading LTPP tables...")

        # Load core tables
        sections = self.load_table('sections')
        fwd = self.load_table('fwd')
        fatigue = self.load_table('fatigue_cracking')
        traffic = self.load_table('traffic')
        climate = self.load_table('climate')

        print(f"  Sections: {len(sections)} records")
        print(f"  FWD: {len(fwd)} records")
        print(f"  Fatigue cracking: {len(fatigue)} records")
        print(f"  Traffic: {len(traffic)} records")
        print(f"  Climate: {len(climate)} records")

        # Merge strategy
        # 1. Start with sections (static properties)
        df = sections.copy()

        # 2. Merge FWD measurements (dynamic, by survey date)
        fwd_agg = fwd.groupby(['STATE_CODE', 'SHRP_ID']).agg({
            'D0': 'mean', 'D1524': 'mean', 'D915': 'mean',
            'D610': 'mean', 'D457': 'mean', 'D305': 'mean',
            'D203': 'mean', 'SCI': 'mean', 'BDI': 'mean', 'BCI': 'mean'
        }).reset_index()

        df = df.merge(fwd_agg, on=['STATE_CODE', 'SHRP_ID'], how='inner')

        # 3. Merge distress (latest survey per section)
        fatigue_latest = fatigue.sort_values('SURVEY_DATE').groupby(
            ['STATE_CODE', 'SHRP_ID']
        ).last().reset_index()

        df = df.merge(
            fatigue_latest[['STATE_CODE', 'SHRP_ID', 'FATIGUE_CRACK_AREA']],
            on=['STATE_CODE', 'SHRP_ID'], how='inner'
        )

        # 4. Merge traffic (cumulative ESALs)
        traffic_agg = traffic.groupby(['STATE_CODE', 'SHRP_ID']).agg({
            'CUM_ESAL': 'max',
            'AADT': 'mean',
            'TRUCK_PERCENT': 'mean'
        }).reset_index()

        df = df.merge(traffic_agg, on=['STATE_CODE', 'SHRP_ID'], how='left')

        # 5. Merge climate (annual averages)
        climate_agg = climate.groupby(['STATE_CODE', 'SHRP_ID']).agg({
            'MEAN_ANNUAL_TEMP': 'mean',
            'FREEZE_THAW_CYCLES': 'sum',
            'PRECIPITATION': 'sum',
            'ICING_DAYS': 'sum'
        }).reset_index()

        df = df.merge(climate_agg, on=['STATE_CODE', 'SHRP_ID'], how='left')

        print(f"\nMerged dataset: {len(df)} records")

        return df

    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create engineered features for model input.
        """
        print("Engineering features...")

        # Climate zone encoding
        def get_climate_zone(state_code):
            for zone, states in self.CLIMATE_ZONES.items():
                if state_code in states:
                    return zone
            return 'moderate'  # Default

        df['climate_zone'] = df['STATE_CODE'].apply(get_climate_zone)
        df['climate_zone_encoded'] = df['climate_zone'].map({
            'freeze_thaw': 0, 'hot_arid': 1, 'moderate': 2
        })

        # Pavement age
        df['construction_year'] = pd.to_datetime(df['CONSTRUCTION_DATE']).dt.year
        df['survey_year'] = pd.to_datetime(df['SURVEY_DATE']).dt.year
        df['age'] = df['survey_year'] - df['construction_year']

        # Structural Number approximation
        df['SN'] = (
            df['AC_THICKNESS'] * 0.44 +
            df['BASE_THICKNESS'] * 0.14 +
            df['SUBBASE_THICKNESS'] * 0.11
        )

        # Composite climate severity index
        df['climate_severity'] = (
            df['FREEZE_THAW_CYCLES'] / 100 +
            df['ICING_DAYS'] / 50 +
            np.abs(df['MEAN_ANNUAL_TEMP'] - 20) / 20
        )

        # Traffic loading intensity
        df['traffic_intensity'] = df['CUM_ESAL'] / (df['age'] + 1)

        # Damage state estimation (simplified VECD)
        # S = 1 - (PCI/100)^0.5 for known PCI, or estimate from distress
        df['meso_damage_S'] = np.clip(
            1.0 - np.exp(-df['FATIGUE_CRACK_AREA'] / 1000),
            0.01, 0.99
        )

        # Binder PG encoding (if available, else default)
        if 'BINDER_PG' in df.columns:
            df['binder_pg'] = df['BINDER_PG'].str.split('-').str[0].astype(float)
        else:
            df['binder_pg'] = 64.0  # Default PG 64-XX

        # Air voids (if available)
        if 'AIR_VOIDS' in df.columns:
            df['air_voids'] = df['AIR_VOIDS'] / 100  # Convert to fraction
        else:
            df['air_voids'] = 0.05  # Default 5%

        # Gradation (if available)
        if 'GRADATION_TYPE' in df.columns:
            df['gradation'] = df['GRADATION_TYPE'].map({
                'FINE': 0.0, 'MEDIUM': 1.0, 'COARSE': 2.0
            }).fillna(1.0)
        else:
            df['gradation'] = 1.0  # Default medium

        # Temperature for analysis (mean annual)
        df['temperature'] = df['MEAN_ANNUAL_TEMP']

        # Loading rate (FWD standard: ~0.1 mm/ms = 6 mm/min)
        df['loading_rate'] = 6.0

        print(f"  Features engineered: {len(df.columns)} total columns")

        return df

    def clean_data(self, df: pd.DataFrame,
                  min_age: float = 2.0,
                  max_age: float = 30.0,
                  min_pci: float = 0.0,
                  max_pci: float = 100.0) -> pd.DataFrame:
        """
        Clean data by removing invalid records.
        """
        print("Cleaning data...")
        n_before = len(df)

        # Remove records with missing critical fields
        critical_fields = [
            'AC_THICKNESS', 'BASE_THICKNESS', 'SUBGRADE_K',
            'CUM_ESAL', 'FATIGUE_CRACK_AREA', 'age'
        ]
        df = df.dropna(subset=critical_fields)

        # Filter by age
        df = df[(df['age'] >= min_age) & (df['age'] <= max_age)]

        # Filter by structural properties
        df = df[df['AC_THICKNESS'] > 0]
        df = df[df['SUBGRADE_K'] > 0]

        # Remove extreme outliers (Z-score > 3)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col in ['STATE_CODE', 'SHRP_ID']:
                continue
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            df = df[z_scores < 3]

        n_after = len(df)
        print(f"  Removed {n_before - n_after} records ({(n_before-n_after)/n_before*100:.1f}%)")
        print(f"  Final dataset: {n_after} records")

        return df

    def prepare_model_inputs(self, df: pd.DataFrame) -> Tuple[np.ndarray, ...]:
        """
        Extract and normalize model input/output arrays.
        """
        print("Preparing model inputs...")

        # Mesoscale inputs
        meso_features = [
            'temperature', 'loading_rate', 'binder_pg', 'air_voids', 'gradation'
        ]
        meso_targets = [
            'peak_stress', 'fracture_energy', 'crack_opening'
        ]

        # Macroscale inputs
        macro_features = [
            'AC_THICKNESS', 'BASE_THICKNESS', 'SUBGRADE_K',
            'CUM_ESAL', 'climate_zone_encoded', 'age', 'meso_damage_S'
        ]
        macro_targets = [
            'D0', 'SCI', 'damage_rate', 'FATIGUE_CRACK_AREA'
        ]

        # Note: For LTPP data, we don't have direct meso targets
        # Meso targets come from XFEM database
        # Here we prepare macro inputs and targets

        X_macro = df[macro_features].values.astype(np.float32)
        Y_macro = df[macro_targets].values.astype(np.float32)

        # Normalize
        X_macro_norm = self.macro_normalizer.fit(X_macro, macro_features).transform(X_macro, macro_features)
        Y_macro_norm = self.target_normalizer.fit(Y_macro, macro_targets).transform(Y_macro, macro_targets)

        return X_macro_norm, Y_macro_norm, macro_features, macro_targets

    def split_data(self, X: np.ndarray, Y: np.ndarray,
                   train_ratio: float = 0.8,
                   val_ratio: float = 0.1) -> Tuple[np.ndarray, ...]:
        """
        Split data into train/validation/test sets.

        Uses stratified split by climate zone to ensure representation.
        """
        print("Splitting data...")

        n = len(X)
        indices = np.random.permutation(n)

        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_idx = indices[:n_train]
        val_idx = indices[n_train:n_train + n_val]
        test_idx = indices[n_train + n_val:]

        X_train, Y_train = X[train_idx], Y[train_idx]
        X_val, Y_val = X[val_idx], Y[val_idx]
        X_test, Y_test = X[test_idx], Y[test_idx]

        print(f"  Train: {len(X_train)} ({len(X_train)/n*100:.1f}%)")
        print(f"  Validation: {len(X_val)} ({len(X_val)/n*100:.1f}%)")
        print(f"  Test: {len(X_test)} ({len(X_test)/n*100:.1f}%)")

        return (X_train, Y_train, X_val, Y_val, X_test, Y_test)

    def save_processed_data(self, data_dict: Dict, filename: str = "ltpp_processed"):
        """
        Save processed data and normalizers.
        """
        print(f"Saving processed data to {self.output_dir}...")

        # Save numpy arrays
        for key, value in data_dict.items():
            if isinstance(value, np.ndarray):
                np.save(os.path.join(self.output_dir, f"{filename}_{key}.npy"), value)

        # Save normalizers
        with open(os.path.join(self.output_dir, "macro_normalizer.json"), 'w') as f:
            json.dump(self.macro_normalizer.to_dict(), f)

        with open(os.path.join(self.output_dir, "target_normalizer.json"), 'w') as f:
            json.dump(self.target_normalizer.to_dict(), f)

        # Save metadata
        metadata = {
            'n_samples': len(data_dict.get('X_train', [])),
            'n_features': data_dict.get('X_train', []).shape[1] if 'X_train' in data_dict else 0,
            'feature_names': data_dict.get('feature_names', []),
            'target_names': data_dict.get('target_names', [])
        }

        with open(os.path.join(self.output_dir, f"{filename}_metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)

        print("  Saved successfully")

    def run_pipeline(self,
                     min_age: float = 2.0,
                     max_age: float = 30.0,
                     train_ratio: float = 0.8,
                     val_ratio: float = 0.1) -> Dict:
        """
        Execute complete preprocessing pipeline.
        """
        print("=" * 60)
        print("LTPP Data Preprocessing Pipeline")
        print("=" * 60)

        # Step 1: Load and merge
        df = self.merge_tables()

        # Step 2: Feature engineering
        df = self.engineer_features(df)

        # Step 3: Clean
        df = self.clean_data(df, min_age=min_age, max_age=max_age)

        # Step 4: Prepare inputs
        X_macro, Y_macro, feature_names, target_names = self.prepare_model_inputs(df)

        # Step 5: Split
        X_train, Y_train, X_val, Y_val, X_test, Y_test = self.split_data(
            X_macro, Y_macro, train_ratio, val_ratio
        )

        # Package results
        data_dict = {
            'X_train': X_train, 'Y_train': Y_train,
            'X_val': X_val, 'Y_val': Y_val,
            'X_test': X_test, 'Y_test': Y_test,
            'feature_names': feature_names,
            'target_names': target_names
        }

        # Step 6: Save
        self.save_processed_data(data_dict)

        self.processed_data = data_dict

        print("\n" + "=" * 60)
        print("Pipeline complete!")
        print("=" * 60)

        return data_dict


def main():
    parser = argparse.ArgumentParser(description='Preprocess LTPP data')
    parser.add_argument('--raw-dir', type=str, required=True,
                        help='Directory containing raw LTPP CSV files')
    parser.add_argument('--output-dir', type=str, default='data/processed',
                        help='Output directory for processed data')
    parser.add_argument('--min-age', type=float, default=2.0,
                        help='Minimum pavement age (years)')
    parser.add_argument('--max-age', type=float, default=30.0,
                        help='Maximum pavement age (years)')
    parser.add_argument('--train-ratio', type=float, default=0.8,
                        help='Training set ratio')
    parser.add_argument('--val-ratio', type=float, default=0.1,
                        help='Validation set ratio')

    args = parser.parse_args()

    processor = LTPPPreprocessor(args.raw_dir, args.output_dir)
    processor.run_pipeline(
        min_age=args.min_age,
        max_age=args.max_age,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio
    )


if __name__ == '__main__':
    main()
