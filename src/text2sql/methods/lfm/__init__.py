"""Method 3: LFM2.5-1.2B-Instruct, prompted and LoRA-fine-tuned to write SQL."""
MODEL_NAME = "LiquidAI/LFM2.5-1.2B-Instruct"


def log(message: str) -> None:
    """Print one progress line for a reader, tagged so a notebook can show these lines and hide library noise.

    :param message: e.g. "step 63/625  loss 0.61  1m05s"
    """
    print(f"[lfm] {message}", flush=True)
