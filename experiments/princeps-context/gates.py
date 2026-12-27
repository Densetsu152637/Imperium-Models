"""What accounting may and may not stand in for. Nothing in this repository calls this yet."""

from cases import load_pins


def authorize(stage: str, receipts: dict) -> None:
    """Refuse full training without a measured deployment-shape run, and release without
    that run and the trained quality verdict of N-9. The lengths come from the pins. CPU
    accounting fixtures satisfy neither stage. Receipts are taken as stated.
    """
    if stage not in ("full_training", "release"):
        raise ValueError(f"unknown stage: {stage}")
    pins = load_pins()
    run = receipts.get("deployment_shape_run") or {}
    if not (
        run.get("measured_on_card") is True
        and type(run.get("native_input_tokens")) is int
        and run["native_input_tokens"] >= pins["native_minimum_input_tokens"]
        and type(run.get("answer_tokens")) is int
        and run["answer_tokens"] >= pins["answer_allowance_tokens"]
        and run.get("outcome") == "completed"
    ):
        raise PermissionError("no measured deployment-shape run at the native length")
    if stage == "release":
        quality = receipts.get("trained_quality") or {}
        if not (quality.get("node") == "N-9" and quality.get("verdict") == "pass"):
            raise PermissionError("no passing trained quality from N-9")
