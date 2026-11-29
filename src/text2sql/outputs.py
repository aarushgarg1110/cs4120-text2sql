"""Where every run's files go: one folder per model, so everything about a model sits together.

outputs/runs/<model>/ holds train/ (how it was trained), adapter/ (its weights) and one folder per
evaluation (devfull/, later test/). outputs/gold/ holds each evaluation's gold queries once, shared
by every model. A --limit run uses the same shape under outputs/smoke/, apart from reported results.
"""
from pathlib import Path

OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"


def model_dir(model: str, smoke: bool = False) -> Path:
    """The folder for everything about one model.

    :param model: the model's name, e.g. "lfm_v2_0shot" or "lfm_v2_lora_train5k"
    :param smoke: True for a --limit run
    :return: outputs/runs/<model>, or outputs/smoke/<model>
    """
    return OUTPUTS / ("smoke" if smoke else "runs") / model


def train_dir(model: str, smoke: bool = False) -> Path:
    """The folder recording how a model was trained.

    :param model: the model's name
    :param smoke: True for a --limit run
    :return: <model folder>/train
    """
    return model_dir(model, smoke) / "train"


def adapter_dir(model: str, smoke: bool = False) -> Path:
    """The folder holding a fine-tuned model's LoRA weights.

    :param model: the model's name
    :param smoke: True for a --limit run
    :return: <model folder>/adapter
    """
    return model_dir(model, smoke) / "adapter"


def eval_dir(model: str, evaluation: str, smoke: bool = False) -> Path:
    """The folder for one evaluation of a model.

    :param model: the model's name
    :param evaluation: what it was evaluated on, e.g. "devfull"
    :param smoke: True for a --limit run
    :return: <model folder>/<evaluation>
    """
    return model_dir(model, smoke) / evaluation


def gold_path(evaluation: str, smoke: bool = False) -> Path:
    """The gold queries for one evaluation, written once and shared by every model.

    :param evaluation: e.g. "devfull"
    :param smoke: True for a --limit run
    :return: outputs/gold/<evaluation>.jsonl, or outputs/smoke/gold/<evaluation>.jsonl
    """
    return OUTPUTS / ("smoke/gold" if smoke else "gold") / f"{evaluation}.jsonl"
