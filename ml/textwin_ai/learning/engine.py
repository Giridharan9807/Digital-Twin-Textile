"""
TexTwin AI
Self Learning Engine
"""

from pathlib import Path

from textwin_ai.learning.factory_simulator import FactorySimulator
from textwin_ai.learning.collector import LearningCollector
from textwin_ai.learning.retrainer import AutoRetrainer
from textwin_ai.learning.evaluator import ModelEvaluator
from textwin_ai.learning.model_manager import ModelManager
from textwin_ai.learning.scheduler import LearningScheduler


class SelfLearningEngine:

    def __init__(self):

        self.simulator = FactorySimulator(machines=100)

        self.collector = LearningCollector()

        self.trainer = AutoRetrainer()

        self.evaluator = ModelEvaluator()

        self.manager = ModelManager()

        self.scheduler = LearningScheduler(
            threshold=500
        )

        self.temp_file = Path(
            "learning_data/incoming/latest_sensor_data.csv"
        )

        self.temp_file.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    def run_cycle(self):

        # 1. Generate new sensor data
        df = self.simulator.step()

        # 2. Save incoming data
        df.to_csv(
            self.temp_file,
            index=False
        )

        # 3. Add data to master dataset
        self.collector.update(
            self.temp_file
        )

        deployed = False
        accuracy = None
        retrained = False

        # 4. Check whether enough NEW data exists
        if self.scheduler.should_retrain():

            # 5. Train new model
            result = self.trainer.train()

            accuracy = result["accuracy"]

            retrained = True

            # 6. Compare new model with current model
            if self.evaluator.should_deploy(
                accuracy
            ):

                self.manager.save_version(
                    result["model"],
                    result["encoder"],
                    accuracy
                )

                deployed = True

            # 7. Remember this retraining point
            self.scheduler.mark_retrained()

        return {

            "recordsGenerated": len(df),

            "datasetSize": self.scheduler.dataset_size(),

            "retrained": retrained,

            "accuracy": accuracy,

            "deployed": deployed

        }