from datetime import datetime, timezone
import uuid

from src.incident_database import IncidentDatabase


class IncidentEngine:
    """Coordinates and stores SmartCrash AI incident information."""

    def __init__(self, database=None):
        self.incidents = []
        self.database = database or IncidentDatabase()

    def create_incident(
        self,
        crash_prediction,
        crash_probabilities=None,
        gps_latitude=None,
        gps_longitude=None,
        occupant_status="not_assessed"
    ):
        incident = {
            "incident_id": str(uuid.uuid4()),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "crash_prediction": crash_prediction,
            "crash_probabilities": crash_probabilities,
            "gps": {
                "latitude": gps_latitude,
                "longitude": gps_longitude
            },
            "occupant_status": occupant_status,
            "status": "detected",
            "system_mode": "prototype_simulation"
        }

        self.incidents.append(incident)
        self.database.save_incident(incident)

        return incident

    def get_incidents(self):
        return self.incidents

    def get_saved_incidents(self):
        return self.database.get_all_incidents()