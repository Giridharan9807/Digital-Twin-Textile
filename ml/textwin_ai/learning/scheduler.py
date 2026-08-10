"""
TexTwin AI
Learning Scheduler
"""

from pathlib import Path
import json
import pandas as pd


class LearningScheduler:

    def __init__(self, threshold=500):

        self.threshold = threshold

        self.dataset = Path(
            "learning_data/processed/master_dataset.csv"
        )

        self.state_file = Path(
            "learning_data/scheduler_state.json"
        )

        self.state_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    def dataset_size(self):

        if not self.dataset.exists():
            return 0

        return len(pd.read_csv(self.dataset))

    def _load_state(self):

        if not self.state_file.exists():
            return {
                "lastRetrainSize": 0
            }

        with open(self.state_file, "r") as file:
            return json.load(file)

    def _save_state(self, size):

        with open(self.state_file, "w") as file:

            json.dump(
                {
                    "lastRetrainSize": size
                },
                file,
                indent=4
            )

    def should_retrain(self):

        current_size = self.dataset_size()

        state = self._load_state()

        last_retrain_size = state["lastRetrainSize"]

        new_records = current_size - last_retrain_size

        return new_records >= self.threshold

    def mark_retrained(self):

        current_size = self.dataset_size()

        self._save_state(current_size)

        return current_size