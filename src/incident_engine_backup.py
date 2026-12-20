from datetime import datetime, timezone
import uuid


class IncidentEngine:
    """Coordinates incident information for the SmartCrash AI prototype."""

    def __init__(self):
        self.incidents = []

    def create_incident(
        self,
        crash_prediction,
        crash_probabilities=None,
        gps_latitude=None,
        gps_longitude=None,
        occupant_status="not_assessed"
    ):
        """Create and store an incident record."""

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
        return incident

    def get_incidents(self):
        """Return all incidents recorded during this session."""
        return self.incidents