import sqlite3
import json
from pathlib import Path


class IncidentDatabase:
    """Stores SmartCrash AI incident records in SQLite."""

    def __init__(self, database_path="data/incidents/smartcrash.db"):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.create_table()

    def connect(self):
        return sqlite3.connect(self.database_path)

    def create_table(self):
        with self.connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS incidents (
                    incident_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    crash_prediction TEXT NOT NULL,
                    crash_probabilities TEXT,
                    gps_latitude REAL,
                    gps_longitude REAL,
                    occupant_status TEXT,
                    status TEXT,
                    system_mode TEXT
                )
            """)

    def save_incident(self, incident):
        gps = incident.get("gps", {})

        with self.connect() as connection:
            connection.execute("""
                INSERT OR REPLACE INTO incidents (
                    incident_id,
                    timestamp_utc,
                    crash_prediction,
                    crash_probabilities,
                    gps_latitude,
                    gps_longitude,
                    occupant_status,
                    status,
                    system_mode
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                incident["incident_id"],
                incident["timestamp_utc"],
                incident["crash_prediction"],
                json.dumps(incident.get("crash_probabilities")),
                gps.get("latitude"),
                gps.get("longitude"),
                incident.get("occupant_status"),
                incident.get("status"),
                incident.get("system_mode")
            ))

    def get_all_incidents(self):
        with self.connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM incidents ORDER BY timestamp_utc DESC"
            ).fetchall()

        incidents = []

        for row in rows:
            incident = dict(row)
            incident["crash_probabilities"] = json.loads(
                incident["crash_probabilities"]
            )

            incident["gps"] = {
                "latitude": incident.pop("gps_latitude"),
                "longitude": incident.pop("gps_longitude")
            }

            incidents.append(incident)

        return incidents