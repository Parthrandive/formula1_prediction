import time
import requests
import json
import logging
from pathlib import Path
import pandas as pd
from typing import Dict, List, Optional, Any
from src.utils.config import JOLPICA_BASE_URL, JOLPICA_CACHE_DIR, START_YEAR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class JolpicaClient:
    """
    Client for Jolpica F1 API (Ergast replacement).
    Handles endpoints, handles rate limits (max 4 requests/sec), 
    and caches responses locally to JSON files.
    """
    def __init__(self, start_year: int = START_YEAR, cache_dir: Path = JOLPICA_CACHE_DIR):
        self.base_url = JOLPICA_BASE_URL
        self.start_year = start_year
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.last_request_time = 0.0
        self.delay = 0.3  # Enforces ~3.3 requests per second max to stay safe (Limit is 4/sec)

    def _wait_for_rate_limit(self):
        """Enforces a time delay between API requests to satisfy the rate limit."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)
        self.last_request_time = time.time()

    def _get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Internal GET request handler with disk-based caching.
        Saves cache matching the endpoint path.
        """
        # Create a safe filename from the endpoint
        safe_name = endpoint.replace("/", "_").replace(".json", "")
        if params:
            param_str = "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
            safe_name = f"{safe_name}_{param_str}"
        cache_file = self.cache_dir / f"{safe_name}.json"

        # Check cache
        if cache_file.exists():
            logger.debug(f"Cache hit: {cache_file.name}")
            with open(cache_file, "r") as f:
                return json.load(f)

        # Cache miss, perform request with rate limit control
        self._wait_for_rate_limit()
        url = f"{self.base_url}/{endpoint}"
        logger.info(f"API Request: {url} with params {params}")
        
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            # Save to cache
            with open(cache_file, "w") as f:
                json.dump(data, f, indent=4)
                
            return data
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching {url}: {e}")
            raise e

    def get_races(self, year: int) -> List[Dict[str, Any]]:
        """Fetch the schedule of races for a specific season."""
        data = self._get(f"{year}.json")
        try:
            return data["MRData"]["RaceTable"]["Races"]
        except KeyError:
            logger.warning(f"No race schedule data found for year {year}")
            return []

    def get_race_results(self, year: int, round_num: int) -> List[Dict[str, Any]]:
        """Fetch results for a specific race round."""
        data = self._get(f"{year}/{round_num}/results.json")
        try:
            return data["MRData"]["RaceTable"]["Races"][0]["Results"]
        except (KeyError, IndexError):
            logger.warning(f"No results found for {year} round {round_num}")
            return []

    def get_qualifying_results(self, year: int, round_num: int) -> List[Dict[str, Any]]:
        """Fetch qualifying results for a specific round."""
        data = self._get(f"{year}/{round_num}/qualifying.json")
        try:
            return data["MRData"]["RaceTable"]["Races"][0]["QualifyingResults"]
        except (KeyError, IndexError):
            logger.warning(f"No qualifying results found for {year} round {round_num}")
            return []

    def get_driver_standings(self, year: int, round_num: int) -> List[Dict[str, Any]]:
        """Fetch driver standings after a specific round."""
        data = self._get(f"{year}/{round_num}/driverStandings.json")
        try:
            return data["MRData"]["StandingsTable"]["StandingsLists"][0]["DriverStandings"]
        except (KeyError, IndexError):
            logger.warning(f"No driver standings found for {year} round {round_num}")
            return []

    def get_constructor_standings(self, year: int, round_num: int) -> List[Dict[str, Any]]:
        """Fetch constructor standings after a specific round."""
        data = self._get(f"{year}/{round_num}/constructorStandings.json")
        try:
            return data["MRData"]["StandingsTable"]["StandingsLists"][0]["ConstructorStandings"]
        except (KeyError, IndexError):
            logger.warning(f"No constructor standings found for {year} round {round_num}")
            return []

    def get_pit_stops(self, year: int, round_num: int) -> List[Dict[str, Any]]:
        """Fetch pit stop data for a specific race round."""
        # Use a high limit to get all pit stops in a single query
        data = self._get(f"{year}/{round_num}/pitstops.json", params={"limit": 100})
        try:
            return data["MRData"]["RaceTable"]["Races"][0]["PitStops"]
        except (KeyError, IndexError):
            logger.warning(f"No pit stops found for {year} round {round_num}")
            return []

    def get_circuits(self) -> List[Dict[str, Any]]:
        """Fetch all historical circuit information (using large limit)."""
        data = self._get("circuits.json", params={"limit": 1000})
        try:
            return data["MRData"]["CircuitTable"]["Circuits"]
        except KeyError:
            return []
            
    def fetch_season_data(self, year: int) -> Dict[str, pd.DataFrame]:
        """
        Convenience method to pull and build session-level dataframes for an entire season.
        """
        logger.info(f"--- Fetching entire Jolpica data for season {year} ---")
        races = self.get_races(year)
        
        race_results_list = []
        qualifying_list = []
        pit_stops_list = []
        
        for race in races:
            round_num = int(race["round"])
            race_name = race["raceName"]
            circuit_id = race["Circuit"]["circuitId"]
            date = race["date"]
            
            logger.info(f"Processing Round {round_num}: {race_name}")
            
            # 1. Race Results
            results = self.get_race_results(year, round_num)
            for res in results:
                driver = res["Driver"]
                constructor = res["Constructor"]
                
                # Check fastest lap details (might not be available for older races, but should be for 2022+)
                fastest_lap_rank = res.get("FastestLap", {}).get("rank", "0")
                fastest_lap_time = res.get("FastestLap", {}).get("Time", {}).get("time", None)
                fastest_lap_speed = res.get("FastestLap", {}).get("AverageSpeed", {}).get("speed", None)
                
                # Try to get finishing time
                time_str = res.get("Time", {}).get("time", None)
                millis = res.get("Time", {}).get("millis", None)
                
                race_results_list.append({
                    "season": year,
                    "round": round_num,
                    "race_name": race_name,
                    "date": date,
                    "circuit_id": circuit_id,
                    "driver_id": driver["driverId"],
                    "driver_number": driver.get("permanentNumber", res["number"]),
                    "driver_code": driver.get("code", ""),
                    "constructor_id": constructor["constructorId"],
                    "grid": int(res["grid"]),
                    "position": int(res["position"]) if res["position"].isdigit() else 99,  # 99 for DNFs/etc.
                    "position_text": res["positionText"],
                    "points": float(res["points"]),
                    "laps": int(res["laps"]),
                    "status": res["status"],
                    "time_millis": int(millis) if millis else None,
                    "time_str": time_str,
                    "fastest_lap_rank": int(fastest_lap_rank) if fastest_lap_rank.isdigit() else None,
                    "fastest_lap_time": fastest_lap_time,
                    "fastest_lap_speed": float(fastest_lap_speed) if fastest_lap_speed else None
                })
            
            # 2. Qualifying Results
            quals = self.get_qualifying_results(year, round_num)
            for q in quals:
                driver = q["Driver"]
                constructor = q["Constructor"]
                qualifying_list.append({
                    "season": year,
                    "round": round_num,
                    "driver_id": driver["driverId"],
                    "constructor_id": constructor["constructorId"],
                    "position": int(q["position"]),
                    "q1": q.get("Q1", None),
                    "q2": q.get("Q2", None),
                    "q3": q.get("Q3", None)
                })
                
            # 3. Pit Stops
            pits = self.get_pit_stops(year, round_num)
            for p in pits:
                pit_stops_list.append({
                    "season": year,
                    "round": round_num,
                    "driver_id": p["driverId"],
                    "stop_number": int(p["stop"]),
                    "lap": int(p["lap"]),
                    "time": p["time"],
                    "duration": p["duration"],
                    "duration_seconds": float(p["duration"].replace(":", "")) if ":" in p["duration"] else float(p["duration"]) if p["duration"].replace(".", "", 1).isdigit() else None
                })
                
        return {
            "race_results": pd.DataFrame(race_results_list),
            "qualifying": pd.DataFrame(qualifying_list),
            "pit_stops": pd.DataFrame(pit_stops_list)
        }

if __name__ == "__main__":
    client = JolpicaClient()
    # Basic quick test
    circuits = client.get_circuits()
    print(f"Retrieved {len(circuits)} circuits successfully!")
    races = client.get_races(2022)
    print(f"Retrieved {len(races)} races for 2022 season!")
