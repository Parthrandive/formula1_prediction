import logging
import fastf1
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from src.utils.config import FASTF1_CACHE_DIR, START_YEAR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class FastF1Loader:
    """
    Wrapper for the FastF1 library. 
    Loads sessions (Practice, Qualifying, Race) using local cache 
    and extracts pre-race features (FP2 consistency, Qualy pace, etc.)
    """
    def __init__(self, cache_dir: Path = FASTF1_CACHE_DIR):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Enable caching
        fastf1.Cache.enable_cache(str(self.cache_dir))
        # Reduce fastf1 logging verbosity to avoid clutter
        fastf1.set_log_level("WARNING")

    def load_session(self, year: int, gp_name: str, session_type: str) -> Optional[fastf1.core.Session]:
        """
        Loads a specific F1 session with caching.
        session_type can be: 'FP1', 'FP2', 'FP3', 'Q' (Qualifying), 'S' (Sprint), 'R' (Race)
        """
        try:
            logger.info(f"Loading FastF1 session: {year} {gp_name} - {session_type}")
            session = fastf1.get_session(year, gp_name, session_type)
            session.load(telemetry=False, weather=True)  # No need for raw high-freq telemetry for pre-race prediction
            return session
        except Exception as e:
            logger.error(f"Error loading FastF1 session {year} {gp_name} - {session_type}: {e}")
            return None

    def extract_fp2_features(self, year: int, gp_name: str) -> pd.DataFrame:
        """
        Extracts practice performance metrics from FP2 (the best indicator of race pace).
        Features calculated per driver:
        - Best lap time (relative to session fastest)
        - Median lap time of long runs (stints >= 5 laps)
        - Consistency (standard deviation of long run lap times)
        - Max stint length (indicates long run commitment)
        """
        session = self.load_session(year, gp_name, "FP2")
        if session is None:
            return pd.DataFrame()

        fp2_data = []
        laps = session.laps
        if laps.empty:
            return pd.DataFrame()

        # Get session absolute fastest lap to calculate deltas
        valid_laps = laps.pick_quicklaps()
        if valid_laps.empty:
            return pd.DataFrame()
            
        session_fastest_time = valid_laps["LapTime"].min().total_seconds()

        # Process each driver
        for driver in session.drivers:
            driver_code = session.get_driver(driver)["Abbreviation"]
            driver_laps = laps.pick_driver(driver)
            
            if driver_laps.empty:
                continue

            # 1. Best Lap Time
            quick_laps = driver_laps.pick_quicklaps()
            if quick_laps.empty:
                best_lap_sec = np.nan
                best_lap_delta = np.nan
            else:
                best_lap_sec = quick_laps["LapTime"].min().total_seconds()
                best_lap_delta = best_lap_sec - session_fastest_time

            # 2. Long Run Performance & Consistency
            # Split into stints and evaluate long runs (stint duration >= 5 laps)
            long_run_times = []
            stint_lengths = []
            
            for stint_num, stint_laps in driver_laps.groupby("Stint"):
                stint_len = len(stint_laps)
                stint_lengths.append(stint_len)
                
                # We want quick laps in this stint (no in/out laps)
                stint_quick = stint_laps.pick_quicklaps()
                if stint_len >= 5 and not stint_quick.empty:
                    long_run_times.extend(stint_quick["LapTime"].dt.total_seconds().tolist())

            max_stint_len = max(stint_lengths) if stint_lengths else 0
            
            if long_run_times:
                fp2_long_run_median = np.median(long_run_times)
                fp2_long_run_std = np.std(long_run_times)
                fp2_long_run_delta = fp2_long_run_median - session_fastest_time
            else:
                fp2_long_run_median = np.nan
                fp2_long_run_std = np.nan
                fp2_long_run_delta = np.nan

            fp2_data.append({
                "season": year,
                "gp_name": gp_name,
                "driver_code": driver_code,
                "fp2_best_lap": best_lap_sec,
                "fp2_best_lap_delta": best_lap_delta,
                "fp2_long_run_median": fp2_long_run_median,
                "fp2_long_run_delta": fp2_long_run_delta,
                "fp2_long_run_consistency": fp2_long_run_std,
                "fp2_max_stint_length": max_stint_len
            })

        return pd.DataFrame(fp2_data)

    def extract_qualy_features(self, year: int, gp_name: str) -> pd.DataFrame:
        """
        Extracts qualifying pace features.
        Features calculated per driver:
        - Best Q1, Q2, Q3 times
        - Speed trap speeds
        - Qualifying delta to pole position
        """
        session = self.load_session(year, gp_name, "Q")
        if session is None:
            return pd.DataFrame()

        qualy_data = []
        laps = session.laps
        if laps.empty:
            return pd.DataFrame()

        # Get pole position time
        quick_laps = laps.pick_quicklaps()
        if quick_laps.empty:
            return pd.DataFrame()
            
        pole_time = quick_laps["LapTime"].min().total_seconds()

        for driver in session.drivers:
            driver_code = session.get_driver(driver)["Abbreviation"]
            driver_laps = laps.pick_driver(driver)
            
            if driver_laps.empty:
                continue

            # Speed trap speed (SpeedST)
            speed_st = driver_laps["SpeedST"].max()
            
            # Retrieve sector times of fastest qualifying lap
            fastest_lap = driver_laps.pick_fastest()
            if fastest_lap is not None and not pd.isna(fastest_lap["LapTime"]):
                best_lap_time = fastest_lap["LapTime"].total_seconds()
                qualy_delta = best_lap_time - pole_time
                s1_time = fastest_lap["Sector1Time"].total_seconds() if not pd.isna(fastest_lap["Sector1Time"]) else np.nan
                s2_time = fastest_lap["Sector2Time"].total_seconds() if not pd.isna(fastest_lap["Sector2Time"]) else np.nan
                s3_time = fastest_lap["Sector3Time"].total_seconds() if not pd.isna(fastest_lap["Sector3Time"]) else np.nan
            else:
                best_lap_time = np.nan
                qualy_delta = np.nan
                s1_time = np.nan
                s2_time = np.nan
                s3_time = np.nan

            qualy_data.append({
                "season": year,
                "gp_name": gp_name,
                "driver_code": driver_code,
                "qualy_best_lap": best_lap_time,
                "qualy_delta_to_pole": qualy_delta,
                "qualy_max_speed_trap": speed_st,
                "qualy_s1_time": s1_time,
                "qualy_s2_time": s2_time,
                "qualy_s3_time": s3_time
            })

        return pd.DataFrame(qualy_data)

    def get_session_weather(self, year: int, gp_name: str, session_type: str) -> Dict[str, Any]:
        """
        Retrieves weather summary for a specific session.
        Returns average ambient temperature, track temperature, humidity, and rainfall indicator.
        """
        session = self.load_session(year, gp_name, session_type)
        if session is None or session.weather_data.empty:
            return {
                "air_temp_avg": np.nan,
                "track_temp_avg": np.nan,
                "humidity_avg": np.nan,
                "rainfall_any": 0
            }

        weather = session.weather_data
        return {
            "air_temp_avg": weather["AirTemp"].mean(),
            "track_temp_avg": weather["TrackTemp"].mean(),
            "humidity_avg": weather["Humidity"].mean(),
            "rainfall_any": int(weather["Rainfall"].any())
        }

if __name__ == "__main__":
    loader = FastF1Loader()
    # Simple smoke test
    fp2_feats = loader.extract_fp2_features(2022, "Bahrain")
    print(fp2_feats.head())
    qualy_feats = loader.extract_qualy_features(2022, "Bahrain")
    print(qualy_feats.head())
