from datetime import datetime, timezone
import uuid

from src.incident_database import IncidentDatabase
from src.severity_assessment import SeverityAssessment
from src.occupant_monitoring import OccupantMonitoring


class IncidentEngine:

    def __init__(self, database=None):
        self.incidents = []
        self.database = database or IncidentDatabase()
        self.severity_assessor = SeverityAssessment()
        self.occupant_monitor = OccupantMonitoring()

    def create_incident(
        self,
        crash_prediction,
        crash_probabilities=None,
        gps_latitude=None,
        gps_longitude=None,
        occupant_status="not_assessed",
        acceleration_magnitude_g=None,
        person_detected=False,
        movement_detected=False,
        motionless_duration_seconds=0,
        incident_id=None
    ):

        if incident_id is None:
            incident_id = str(uuid.uuid4())

        severity = self.severity_assessor.assess_impact(
            acceleration_magnitude_g
        )

        occupant_assessment = self.occupant_monitor.assess_occupant(
            person_detected=person_detected,
            movement_detected=movement_detected,
            motionless_duration_seconds=motionless_duration_seconds
        )

        incident = {
            "incident_id": incident_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "crash_prediction": crash_prediction,
            "crash_probabilities": crash_probabilities or {},
            "impact_assessment": severity,
            "occupant_assessment": occupant_assessment,
            "gps": {
                "latitude": gps_latitude,
                "longitude": gps_longitude
            },
            "occupant_status": occupant_assessment["occupant_status"],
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
