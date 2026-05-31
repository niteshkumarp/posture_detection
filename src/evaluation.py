import time
import numpy as np
import matplotlib.pyplot as plt

class PerformanceEvaluator:
    def __init__(self):
        self.fps_log = []
        self.accuracy_log = [] # 1 for correct, 0 for incorrect (compared to ground truth)
        self.start_time = time.time()

    def log_fps(self, fps):
        self.fps_log.append(fps)

    def log_accuracy(self, predicted_status, ground_truth_status):
        """
        Logs prediction accuracy. 
        Note: In a real scenario, ground truth comes from dataset labels.
        """
        is_correct = 1 if predicted_status == ground_truth_status else 0
        self.accuracy_log.append(is_correct)

    def calculate_metrics(self):
        """Calculates final metrics: Average FPS, Precision, Recall, F1."""
        if not self.fps_log:
            return {}

        avg_fps = np.mean(self.fps_log)
        
        # Placeholder metrics as ground truth is usually external
        # Precision = TP / (TP + FP)
        # Recall = TP / (TP + FN)
        
        metrics = {
            "Average FPS": avg_fps,
            "Total Frames Processed": len(self.fps_log),
            "Processing Time": time.time() - self.start_time
        }
        
        return metrics

    def plot_results(self, save_path="../outputs/performance_graph.png"):
        """Generates and saves accuracy/FPS graphs."""
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.fps_log)
        plt.title("FPS over Time")
        plt.xlabel("Frames")
        plt.ylabel("FPS")

        if self.accuracy_log:
            plt.subplot(1, 2, 2)
            plt.hist(self.accuracy_log)
            plt.title("Prediction Accuracy Distribution")
            plt.xticks([0, 1], ["Incorrect", "Correct"])
        
        plt.tight_layout()
        plt.savefig(save_path)
        print(f"Performance graph saved to {save_path}")

if __name__ == "__main__":
    # Test Evaluator
    evaluator = PerformanceEvaluator()
    for _ in range(100):
        evaluator.log_fps(np.random.randint(25, 30))
        evaluator.log_accuracy("Correct", "Correct")
    
    print(evaluator.calculate_metrics())
    evaluator.plot_results()
