from pathlib import Path


def report_path_for_submission(submission_id: int) -> Path:
    return Path("reports") / f"submission_{submission_id}.pdf"
