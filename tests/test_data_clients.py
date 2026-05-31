import pytest
import os
from pathlib import Path
from src.data.jolpica_client import JolpicaClient
from src.data.fastf1_loader import FastF1Loader
from src.data.openf1_client import OpenF1Client
from src.data.data_merger import DataMerger

def test_jolpica_client_circuits():
    """Verify that Jolpica client fetches circuit listings correctly."""
    client = JolpicaClient()
    circuits = client.get_circuits()
    assert isinstance(circuits, list)
    if circuits:
        assert "circuitId" in circuits[0]

def test_fastf1_loader_weather():
    """Test loading weather details for a specific GP."""
    loader = FastF1Loader()
    weather = loader.get_session_weather(2022, "Bahrain", "R")
    assert isinstance(weather, dict)
    assert "air_temp_avg" in weather
    assert "track_temp_avg" in weather

def test_openf1_client_meetings():
    """Test OpenF1 client retrieves meeting keys."""
    client = OpenF1Client()
    meetings = client.get_meetings(2023)
    assert isinstance(meetings, list)
    if meetings:
        assert "meeting_key" in meetings[0]

def test_data_merger_gp_mapping():
    """Verify GP name alignment logic between Jolpica and FastF1."""
    merger = DataMerger()
    mapping = merger.get_gp_name_mapping(2022)
    assert isinstance(mapping, dict)
    assert 1 in mapping
    assert "Bahrain" in mapping[1]
