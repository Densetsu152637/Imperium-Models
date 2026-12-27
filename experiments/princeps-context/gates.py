"""What accounting may and may not stand in for."""


def authorize(stage: str, receipts: dict, minimum_tokens: int = 1_000_000) -> None:
    """Refuse full training without a measured deployment-shape run, and release without
    that run and the trained quality verdict of N-9. CPU accounting fixtures satisfy neither.
    """
    if stage not in ("full_training", "release"):
        raise ValueError(f"unknown stage: {stage}")
    run = receipts.get("deployment_shape_run") or {}
    if not (
        run.get("measured_on_card") is True
        and type(run.get("native_input_tokens")) is int
        and run["native_input_tokens"] >= minimum_tokens
        and type(run.get("answer_tokens")) is int
        and run["answer_tokens"] > 0
        and run.get("outcome") == "completed"
    ):
        raise PermissionError("no measured deployment-shape run at the native length")
    if stage == "release":
        quality = receipts.get("trained_quality") or {}
        if not (quality.get("node") == "N-9" and quality.get("verdict") == "pass"):
            raise PermissionError("no passing trained quality from N-9")
