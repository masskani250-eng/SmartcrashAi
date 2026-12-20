from datetime import datetime, timezone


class OccupantMonitoring:
    """
    Prototype occupant monitoring module.

    Records visible movement indicators.
    Does not diagnose consciousness or medical conditions.
    """

    def assess_occupant(
        self,
        person_detected=False,
        movement_detected=False,
        motionless_duration_seconds=0
    ):

        if not person_detected:
            status = "person_not_detected"

        elif movement_detected:
            status = "movement_detected"

        elif motionless_duration_seconds >= 30:
            status = "prolonged_motionlessness"

        else:
            status = "no_movement_observed"

        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "person_detected": person_detected,
            "movement_detected": movement_detected,
            "motionless_duration_seconds": motionless_duration_seconds,
            "occupant_status": status,
            "assessment_type": "experimental_visual_indicator",
            "medical_assessment": False
        }