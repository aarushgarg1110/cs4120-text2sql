"""Tests for outputs.py: where every run's files go."""
from pathlib import Path

from text2sql.outputs import OUTPUTS, adapter_dir, eval_dir, gold_path, model_dir, train_dir

REPO = Path(__file__).resolve().parents[1]


class TestModelDir:
    """model_dir(model, smoke=False) -> outputs/runs/<model>, or outputs/smoke/<model> for a --limit run."""

    def test_outputs_is_the_repo_folder(self):
        """paths don't depend on the folder a script is run from."""

        assert OUTPUTS == REPO / "outputs"

    def test_real_runs_go_under_runs(self):
        """every file about one model lives in one folder."""

        assert model_dir("lfm_v2_lora_train5k") == OUTPUTS / "runs" / "lfm_v2_lora_train5k"

    def test_smoke_runs_stay_out_of_runs(self):
        """--limit runs go to outputs/smoke/, so they never mix with reported results."""

        assert model_dir("lfm_v2_lora_train5k_limit160", smoke=True) == OUTPUTS / "smoke" / "lfm_v2_lora_train5k_limit160"


class TestRunFolders:
    """train_dir, adapter_dir, eval_dir -> a model folder's train/, adapter/ and <evaluation>/ subfolders."""

    def test_training_adapter_and_each_evaluation_get_their_own_folder(self):
        """train/ records how a model was trained, adapter/ holds its weights, each evaluation gets a folder."""

        root = model_dir("lfm_v2_lora_train5k")
        folders = (train_dir("lfm_v2_lora_train5k"), adapter_dir("lfm_v2_lora_train5k"),
                   eval_dir("lfm_v2_lora_train5k", "devfull"))
        assert folders == (root / "train", root / "adapter", root / "devfull")

    def test_smoke_flag_passes_through(self):
        """a smoke run's subfolders sit under outputs/smoke/ too."""

        assert eval_dir("lfm_v2_0shot", "dev500_limit16", smoke=True) == OUTPUTS / "smoke" / "lfm_v2_0shot" / "dev500_limit16"


class TestGoldPath:
    """gold_path(evaluation, smoke=False) -> outputs/gold/<evaluation>.jsonl, shared by every model."""

    def test_one_gold_file_per_evaluation(self):
        """every model's devfull run is scored against the same gold file."""

        assert gold_path("devfull") == OUTPUTS / "gold" / "devfull.jsonl"

    def test_smoke_gold_stays_with_smoke_runs(self):
        """a --limit evaluation's shorter gold file never replaces the real one."""

        assert gold_path("dev500_limit16", smoke=True) == OUTPUTS / "smoke" / "gold" / "dev500_limit16.jsonl"
