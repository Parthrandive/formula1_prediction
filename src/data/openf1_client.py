import time
import requests
import json
import logging
from pathlib import Path
import pandas as pd
from typing import Dict, List, Optional, Any
from src.utils.config import OPENF1_BASE_URL, OPENF1_CACHE_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

class OpenF1Client:
    """
    Client for OpenF1 API (historical data from 2023 season onwards).
    Provides stint, weather, intervals, and session details.
    """
    def __init__(self, cache_dir: Path = OPENF1_CACHE_DIR):
        self.base_url = OPENF1_BASE_URL
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.last_request_time = 0.0
        self.delay = 0.35  # Enforces safe querying speed to respect rate limits

    def _wait_for_rate_limit(self):
        elapsed = time.time() - self.last_request_time
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)
        self.last_request_time = time.time()

    def _get(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Internal GET request handler with response disk-caching."""
        safe_name = endpoint.replace("/", "_")
        if params:
            param_str = "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
            safe_name = f"{safe_name}_{param_str}"
        cache_file = self.cache_dir / f"{safe_name}.json"

        # Check cache
        if cache_file.exists():
            logger.debug(f"OpenF1 cache hit: {cache_file.name}")
            with open(cache_file, "r") as f:
                return json.load(f)

        # Cache miss, call API
        self._wait_for_rate_limit()
        url = f"{self.base_url}/{endpoint}"
        logger.info(f"OpenF1 API Request: {url} with params {params}")

        try:
            response = requests.get(url, params=params, timeout=12)
            response.raise_for_status()
            data = response.json()
            
            # Save to cache
            with open(cache_file, "w") as f:
                json.dump(data, f, indent=4)
                
            return data
        except requests.exceptions.RequestException as e:
            logger.error(f"Error fetching from OpenF1: {e}")
            return []

    def get_meetings(self, year: int) -> List[Dict[str, Any]]:
        """Fetch Grand Prix meetings for a season."""
        return self._get("meetings", params={"year": year})

    def get_sessions(self, meeting_key: int) -> List[Dict[str, Any]]:
        """Fetch sessions for a specific meeting."""
        return self._get("sessions", params={"meeting_key": meeting_key})

    def get_stints(self, session_key: int, driver_number: Optional[int] = None) -> List[Dict[str, Any]]:
        """Fetch tire stint information for a specific session."""
        params = {"session_key": session_key}
        if driver_number is not None:
            params["driver_number"] = driver_number
        return self._get("stints", params=params)

    def get_weather(self, session_key: int) -> List[Dict[str, Any]]:
        """Fetch weather data points for a session."""
        return self._get("weather", params={"session_key": session_key})

    def get_pit_stops(self, session_key: int) -> List[Dict[str, Any]]:
        """Fetch precise pit stop timelines for a session."""
        return self._get("pit", params={"session_key": session_key})

    def fetch_stints_df(self, session_key: int) -> pd.DataFrame:
        """Fetch stints and return as a Pandas DataFrame."""
        stints = self.get_stints(session_key)
        if not stints:
            return pd.DataFrame()
        return pd.DataFrame(stints)

if __name__ == "__main__":
    client = OpenF1Client()
    # Smoke test on a 2023 meeting key
    meetings = client.get_meetings(2023)
    if meetings:
        first_meeting = meetings[0]
        print(f"First 2023 Meeting: {first_meeting['meeting_name']} (Key: {first_meeting['meeting_key']})")
        sessions = client.get_sessions(first_meeting['meeting_key'])
        if sessions:
            first_session = sessions[0]
            print(f"First Session: {first_session['session_name']} (Key: {first_session['session_key']})")
            stints = client.get_stints(first_session['session_key'])
            print(f"Stints count: {len(stints)}")
