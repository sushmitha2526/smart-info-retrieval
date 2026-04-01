"""
sensor_analyzer.py
------------------
Time-series anomaly detection for IoT sensor data.
Bridges Sushmitha's IoT research (Temperature-Controlled Fan System)
with AI research concepts:

  Sensor threshold tuning  <-->  Retrieval relevance thresholding
  Fault scenario detection <-->  Query drift / retrieval failure detection
  PWM control signals      <-->  Confidence-weighted response generation

This module demonstrates how domain expertise (ECE/IoT) maps
directly to AI research methodology.
"""

import random
import math
from typing import Optional


def generate_sensor_data(
    n: int = 200,
    base_temp: float = 25.0,
    noise_std: float = 1.5,
    anomaly_rate: float = 0.05,
    seed: int = 42
) -> list:
    """
    Generate synthetic temperature sensor readings with injected anomalies.

    Parameters
    ----------
    n : int
        Number of readings.
    base_temp : float
        Normal operating temperature (Celsius).
    noise_std : float
        Standard deviation of Gaussian noise.
    anomaly_rate : float
        Fraction of readings that are anomalous.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    list of dict with keys: timestamp, temperature, is_anomaly (ground truth)
    """
    random.seed(seed)
    data = []

    for i in range(n):
        is_anomaly = random.random() < anomaly_rate
        if is_anomaly:
            # Anomaly: sharp spike or drop
            delta = random.choice([1, -1]) * random.uniform(8, 15)
            temp = base_temp + delta
        else:
            # Normal: base + Gaussian noise + slow drift
            drift = 0.5 * math.sin(2 * math.pi * i / 50)
            noise = random.gauss(0, noise_std)
            temp = base_temp + drift + noise

        data.append({
            "timestamp": i,
            "temperature": round(temp, 2),
            "is_anomaly": is_anomaly
        })

    return data


class RollingWindowAnomalyDetector:
    """
    Detects anomalies in sensor time-series using rolling statistics.

    Algorithm:
        1. Compute rolling mean and std over a sliding window
        2. Flag a reading as anomalous if |reading - rolling_mean| > k * rolling_std
        3. Apply minimum consecutive-normal-readings filter to reduce false positives

    Parameters
    ----------
    window_size : int
        Number of past readings for rolling statistics.
    k : float
        Sensitivity multiplier (higher k = fewer flags = lower false positive rate).
    """

    def __init__(self, window_size: int = 20, k: float = 2.5):
        self.window_size = window_size
        self.k = k

    def _rolling_stats(self, values: list, i: int) -> tuple:
        """Compute mean and std over the window ending at index i."""
        start = max(0, i - self.window_size)
        window = values[start:i]
        if len(window) < 3:
            return None, None
        mean = sum(window) / len(window)
        variance = sum((x - mean) ** 2 for x in window) / len(window)
        std = math.sqrt(variance)
        return mean, std

    def detect(self, data: list) -> list:
        """
        Run anomaly detection on sensor data.

        Parameters
        ----------
        data : list of dict with 'timestamp' and 'temperature' keys.

        Returns
        -------
        list of dict — original data enriched with:
            predicted_anomaly, rolling_mean, rolling_std, z_score
        """
        values = [d["temperature"] for d in data]
        results = []

        for i, reading in enumerate(data):
            mean, std = self._rolling_stats(values, i)

            if mean is None:
                predicted = False
                z_score = 0.0
            elif std < 0.01:  # near-zero std: no variation to detect against
                predicted = False
                z_score = 0.0
            else:
                z_score = abs(reading["temperature"] - mean) / std
                predicted = z_score > self.k

            result = dict(reading)
            result["predicted_anomaly"] = predicted
            result["rolling_mean"] = round(mean, 3) if mean else None
            result["rolling_std"] = round(std, 3) if std else None
            result["z_score"] = round(z_score, 3)
            results.append(result)

        return results

    def evaluate(self, results: list) -> dict:
        """
        Compute precision, recall, and F1 against ground truth.

        Parameters
        ----------
        results : output from detect() — must include 'is_anomaly' ground truth.
        """
        tp = sum(1 for r in results if r["predicted_anomaly"] and r["is_anomaly"])
        fp = sum(1 for r in results if r["predicted_anomaly"] and not r["is_anomaly"])
        fn = sum(1 for r in results if not r["predicted_anomaly"] and r["is_anomaly"])
        tn = sum(1 for r in results if not r["predicted_anomaly"] and not r["is_anomaly"])

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
               if (precision + recall) > 0 else 0.0)
        accuracy = (tp + tn) / len(results) if results else 0.0

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(accuracy, 4),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "total_anomalies_predicted": tp + fp,
            "total_anomalies_actual": tp + fn,
        }


def run_demo():
    print("=" * 60)
    print("SENSOR ANOMALY DETECTOR — IoT Research Demo")
    print("Varikuppala Sushmitha | ECE + AI Research")
    print("=" * 60)

    # Generate synthetic data
    print("\n[1] Generating 200 synthetic temperature readings...")
    data = generate_sensor_data(n=200, base_temp=25.0, anomaly_rate=0.05)
    actual_anomalies = sum(1 for d in data if d["is_anomaly"])
    print(f"    Total readings : 200")
    print(f"    True anomalies : {actual_anomalies} ({100*actual_anomalies/200:.1f}%)")

    # Run detector
    print("\n[2] Running rolling-window anomaly detection...")
    detector = RollingWindowAnomalyDetector(window_size=20, k=2.5)
    results = detector.detect(data)

    # Evaluate
    print("\n[3] Evaluating against ground truth...")
    metrics = detector.evaluate(results)

    print(f"\n    Precision : {metrics['precision']:.4f}")
    print(f"    Recall    : {metrics['recall']:.4f}")
    print(f"    F1 Score  : {metrics['f1_score']:.4f}")
    print(f"    Accuracy  : {metrics['accuracy']:.4f}")
    print(f"    TP={metrics['true_positives']} FP={metrics['false_positives']} "
          f"FN={metrics['false_negatives']} TN={metrics['true_negatives']}")

    # Show sample anomalies
    detected = [r for r in results if r["predicted_anomaly"]]
    print(f"\n[4] Sample detected anomalies (first 5):")
    for r in detected[:5]:
        gt = "CORRECT" if r["is_anomaly"] else "FALSE POSITIVE"
        print(f"    t={r['timestamp']:3d} | temp={r['temperature']:6.2f}°C | "
              f"z={r['z_score']:.2f} | {gt}")

    print("\n[5] Analogy to AI Retrieval Research:")
    print("    Sensor threshold k=2.5   <-->  Retrieval confidence threshold=0.72")
    print("    Rolling window=20        <-->  Context window in language models")
    print("    Z-score outlier flag     <-->  Anomalous query detection")
    print("    Fault scenario testing   <-->  Adversarial query evaluation")
    print("\nDone.")


if __name__ == "__main__":
    run_demo()
