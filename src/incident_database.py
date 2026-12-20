
import sqlite3
import json
from pathlib import Path


class IncidentDatabase:
    """Stores SmartCrash AI incident records in SQLite."""

    def __init__(self, database_path="data/incidents/smartcrash.db"):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)

        self.create_table()
        self.upgrade_table()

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
                    system_mode TEXT,
                    impact_assessment TEXT,
                    occupant_assessment TEXT
                )
            """)

    def upgrade_table(self):
        """Add new assessment columns without deleting existing records."""

        with self.connect() as connection:
            columns = [
                row[1] for row in
                connection.execute("PRAGMA table_info(incidents)")
            ]

            if "impact_assessment" not in columns:
                connection.execute("""
                    ALTER TABLE incidents
                    ADD COLUMN impact_assessment TEXT
                """)

            if "occupant_assessment" not in columns:
                connection.execute("""
                    ALTER TABLE incidents
                    ADD COLUMN occupant_assessment TEXT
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
                    system_mode,
                    impact_assessment,
                    occupant_assessment
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                incident["incident_id"],
                incident["timestamp_utc"],
                incident["crash_prediction"],
                json.dumps(incident.get("crash_probabilities")),
                gps.get("latitude"),
                gps.get("longitude"),
                incident.get("occupant_status"),
                incident.get("status"),
                incident.get("system_mode"),
                json.dumps(incident.get("impact_assessment")),
                json.dumps(incident.get("occupant_assessment"))
            ))

    def get_all_incidents(self):
        with self.connect() as connection:
            connection.row_factory = sqlite3.Row

            rows = connection.execute("""
                SELECT * FROM incidents
                ORDER BY timestamp_utc DESC
            """).fetchall()

        incidents = []

        for row in rows:
            incident = dict(row)

            incident["crash_probabilities"] = (
                json.loads(incident["crash_probabilities"])
                if incident["crash_probabilities"] is not None
                else None
            )

            incident["impact_assessment"] = (
                json.loads(incident["impact_assessment"])
                if incident["impact_assessment"] is not None
                else None
            )

            incident["occupant_assessment"] = (
                json.loads(incident["occupant_assessment"])
                if incident["occupant_assessment"] is not None
                else None
            )

            incident["gps"] = {
                "latitude": incident.pop("gps_latitude"),
                "longitude": incident.pop("gps_longitude")
            }

            incidents.append(incident)

        return incidents
