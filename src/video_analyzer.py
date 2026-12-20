
import cv2
from pathlib import Path


class VideoAnalyzer:
    """
    Experimental video analyzer.

    Detects significant visual changes between video frames.
    These are candidate events, not confirmed vehicle crashes.
    """

    def __init__(self, video_path):
        self.video_path = str(video_path)

    def analyze(self, sample_interval_seconds=0.5):

        video = cv2.VideoCapture(self.video_path)

        if not video.isOpened():
            raise ValueError(
                f"Could not open video: {self.video_path}"
            )

        fps = video.get(cv2.CAP_PROP_FPS)
        total_frames = video.get(cv2.CAP_PROP_FRAME_COUNT)

        if fps <= 0 or total_frames <= 0:
            video.release()
            raise ValueError("Invalid video information.")

        duration = total_frames / fps
        sample_interval = max(
            1,
            int(fps * sample_interval_seconds)
        )

        previous_frame = None
        events = []
        frame_number = 0

        while True:

            success, frame = video.read()

            if not success:
                break

            if frame_number % sample_interval == 0:

                gray = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2GRAY
                )

                gray = cv2.resize(gray, (320, 180))

                if previous_frame is not None:

                    difference = cv2.absdiff(
                        previous_frame,
                        gray
                    )

                    change_score = float(
                        difference.mean()
                    )

                    # Experimental visual-change threshold.
                    if change_score >= 25:

                        events.append({
                            "timestamp_seconds": round(
                                frame_number / fps, 2
                            ),
                            "visual_change_score": round(
                                change_score, 2
                            ),
                            "event_type": "candidate_visual_event"
                        })

                previous_frame = gray

            frame_number += 1

        video.release()

        return {
            "video_path": self.video_path,
            "duration_seconds": round(duration, 2),
            "fps": round(fps, 2),
            "total_frames": int(total_frames),
            "sample_interval_seconds": sample_interval_seconds,
            "candidate_events": events,
            "analysis_type": "experimental_visual_change_detection",
            "confirmed_crash": False
        }
