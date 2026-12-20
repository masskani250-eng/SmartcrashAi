class SeverityAssessment:
    """
    Experimental impact-severity indicator.

    This module does not diagnose injuries or predict
    actual medical outcomes.
    """

    def assess_impact(self, acceleration_magnitude_g=None):

        if acceleration_magnitude_g is None:
            return {
                "impact_level": "unknown",
                "impact_value_g": None,
                "assessment_type": "experimental_sensor_indicator",
                "medical_assessment": False
            }

        if acceleration_magnitude_g < 0:
            raise ValueError("Acceleration magnitude cannot be negative.")

        if acceleration_magnitude_g < 2:
            impact_level = "low"
        elif acceleration_magnitude_g < 5:
            impact_level = "moderate"
        else:
            impact_level = "high"

        return {
            "impact_level": impact_level,
            "impact_value_g": acceleration_magnitude_g,
            "assessment_type": "experimental_sensor_indicator",
            "medical_assessment": False
        }