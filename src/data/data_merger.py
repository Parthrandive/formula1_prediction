import logging
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from src.data.jolpica_client import JolpicaClient
from src.data.fastf1_loader import FastF1Loader
from src.data.openf1_client import OpenF1Client
from src.utils.config import (
    RACES_METADATA_FILE, PROCESSED_DATA_DIR, START_YEAR
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class DataMerger:
    """
    Orchestrates the entire F1 data gathering and merging pipeline.
    Combines Jolpica standings/results with FastF1 FP2/Qualy features.
    Outputs a consolidated Parquet file for ML modeling.
    """
    def __init__(self, start_year: int = START_YEAR):
        self.start_year = start_year
        self.jolpica = JolpicaClient(start_year=start_year)
        self.fastf1 = FastF1Loader()
        self.openf1 = OpenF1Client()
        self.processed_dir = Path(PROCESSED_DATA_DIR)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def get_gp_name_mapping(self, year: int) -> dict:
        """
        FastF1 and Jolpica sometimes use slightly different GP names.
        This provides a round-to-GP-name mapping from Jolpica schedule 
        to load sessions from FastF1 accurately.
        """
        races = self.jolpica.get_races(year)
        mapping = {}
        for r in races:
            round_num = int(r["round"])
            # Remove "Grand Prix" to align names for FastF1
            gp_name = r["raceName"].replace("Grand Prix", "").strip()
            # Handle special name mappings if necessary
            if "Emilia Romagna" in gp_name:
                gp_name = "Imola"
            elif "United States" in gp_name:
                gp_name = "USA"
            elif "Saudi Arabia" in gp_name:
                gp_name = "Saudi Arabia"
            elif "Abu Dhabi" in gp_name:
                gp_name = "Abu Dhabi"
                
            mapping[round_num] = gp_name
        return mapping

    def fetch_and_merge_season(self, year: int) -> pd.DataFrame:
        """
        Gathers Jolpica results, standings, FastF1 FP2 practice stats,
        Qualy stats, and merges them into a single season DataFrame.
        """
        logger.info(f"====== PIPELINE: Processing Season {year} ======")
        
        # 1. Fetch Jolpica Data
        jolpica_data = self.jolpica.fetch_season_data(year)
        race_results = jolpica_data["race_results"]
        qualifying = jolpica_data["qualifying"]
        pit_stops = jolpica_data["pit_stops"]
        
        if race_results.empty:
            logger.warning(f"No race results available for season {year}. Skipping.")
            return pd.DataFrame()

        # Get GP name mapping for FastF1 loading
        gp_mapping = self.get_gp_name_mapping(year)
        
        fp2_season_list = []
        qualy_season_list = []
        weather_season_list = []

        # 2. Iterate rounds and fetch FastF1 details
        for round_num, gp_name in gp_mapping.items():
            # Skip if no race results exist for this round (race hasn't happened yet)
            round_results = race_results[race_results["round"] == round_num]
            if round_results.empty:
                continue
                
            logger.info(f"Fetching FastF1 metrics for round {round_num}: {gp_name}")
            
            # Extract FP2 Practice Features
            fp2_df = self.fastf1.extract_fp2_features(year, gp_name)
            if not fp2_df.empty:
                fp2_df["round"] = round_num
                fp2_season_list.append(fp2_df)
                
            # Extract Qualifying features
            qualy_df = self.fastf1.extract_qualy_features(year, gp_name)
            if not qualy_df.empty:
                qualy_df["round"] = round_num
                qualy_season_list.append(qualy_df)

            # Extract Weather
            weather = self.fastf1.get_session_weather(year, gp_name, "R")
            weather["season"] = year
            weather["round"] = round_num
            weather_season_list.append(weather)

        # 3. Concatenate FastF1 data lists
        fp2_master = pd.concat(fp2_season_list, ignore_index=True) if fp2_season_list else pd.DataFrame()
        qualy_master = pd.concat(qualy_season_list, ignore_index=True) if qualy_season_list else pd.DataFrame()
        weather_master = pd.DataFrame(weather_season_list) if weather_season_list else pd.DataFrame()

        # 4. Integrate Standings (Driver & Constructor standings before the race)
        # For pre-race prediction, standings should be from the previous round (round - 1)
        standings_list = []
        for round_num in race_results["round"].unique():
            prev_round = round_num - 1
            if prev_round == 0:
                # First round of the season, everyone starts with 0 points, rank based on last year or grid
                # We will assign zeros
                drivers = race_results[race_results["round"] == round_num]["driver_id"].unique()
                for d in drivers:
                    standings_list.append({
                        "season": year,
                        "round": round_num,
                        "driver_id": d,
                        "driver_standings_points": 0.0,
                        "driver_standings_pos": 0
                    })
            else:
                standings = self.jolpica.get_driver_standings(year, prev_round)
                for s in standings:
                    standings_list.append({
                        "season": year,
                        "round": round_num,
                        "driver_id": s["Driver"]["driverId"],
                        "driver_standings_points": float(s["points"]),
                        "driver_standings_pos": int(s["position"])
                    })
                    
        driver_standings_df = pd.DataFrame(standings_list)

        # Merge Standings data onto main race_results
        df = pd.merge(
            race_results, 
            driver_standings_df, 
            on=["season", "round", "driver_id"], 
            how="left"
        )

        # Fill missing standings (e.g. replacement drivers who haven't scored points)
        df["driver_standings_points"] = df["driver_standings_points"].fillna(0.0)
        df["driver_standings_pos"] = df["driver_standings_pos"].fillna(20).astype(int)

        # 5. Merge FastF1 features
        # FastF1 uses three-letter driver_code (e.g. 'VER', 'HAM'). Jolpica results have 'driver_code'.
        # Let's perform joins using driver_code & season/round
        if not fp2_master.empty:
            fp2_master = fp2_master.rename(columns={"driver_code": "driver_code_ff1"})
            # Align case
            df["driver_code_upper"] = df["driver_code"].str.upper()
            fp2_master["driver_code_upper"] = fp2_master["driver_code_ff1"].str.upper()
            
            df = pd.merge(
                df, 
                fp2_master.drop(columns=["gp_name"]), 
                on=["season", "round", "driver_code_upper"], 
                how="left"
            )
            df = df.drop(columns=["driver_code_ff1", "driver_code_upper"])
            
        if not qualy_master.empty:
            qualy_master = qualy_master.rename(columns={"driver_code": "driver_code_ff1"})
            df["driver_code_upper"] = df["driver_code"].str.upper()
            qualy_master["driver_code_upper"] = qualy_master["driver_code_ff1"].str.upper()
            
            df = pd.merge(
                df, 
                qualy_master.drop(columns=["gp_name"]), 
                on=["season", "round", "driver_code_upper"], 
                how="left"
            )
            df = df.drop(columns=["driver_code_ff1", "driver_code_upper"])

        # 6. Merge Weather
        if not weather_master.empty:
            df = pd.merge(df, weather_master, on=["season", "round"], how="left")

        return df

    def run_pipeline(self, end_year: int = 2025) -> pd.DataFrame:
        """
        Runs the full merger pipeline across all seasons in our scope.
        Consolidates results and caches the master dataset as a Parquet file.
        """
        all_seasons_data = []
        
        for year in range(self.start_year, end_year + 1):
            try:
                season_df = self.fetch_and_merge_season(year)
                if not season_df.empty:
                    all_seasons_data.append(season_df)
            except Exception as e:
                logger.error(f"Failed to process season {year}: {e}")
                continue

        if not all_seasons_data:
            logger.error("No data fetched. Pipeline failed.")
            return pd.DataFrame()

        master_df = pd.concat(all_seasons_data, ignore_index=True)
        
        # Save to parquet
        logger.info(f"Saving merged master dataset to {RACES_METADATA_FILE}")
        master_df.to_parquet(RACES_METADATA_FILE, index=False)
        logger.info(f"Merged dataset shape: {master_df.shape}")
        
        return master_df

if __name__ == "__main__":
    merger = DataMerger()
    # Smoke test on a single year
    df = merger.run_pipeline(end_year=2022)
    print("Pipeline run complete!")
    print(df.info())
