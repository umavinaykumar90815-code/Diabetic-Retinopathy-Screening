import numpy as np
from dataclasses import dataclass
from typing import Dict

@dataclass
class PHCConfig:
    total_patients: int = 100
    arrival_interval_mean_min: float = 6.0
    quality_rejection_rate: float = 0.12
    recapture_delay_sec: float = 25.0
    clinician_review_budget_sec: float = 30.0
    network_bandwidth_kbps: float = 256.0
    fundus_image_size_kb: float = 1800.0

class RuralCapacityTwin:
    def __init__(self, config: PHCConfig = PHCConfig()):
        self.cfg = config

    def run_simulation(self) -> Dict:
        np.random.seed(42)

        cloud_transmission_times = []
        cloud_total_latencies = []
        for _ in range(self.cfg.total_patients):
            transfer_time = (self.cfg.fundus_image_size_kb * 8) / self.cfg.network_bandwidth_kbps
            cloud_inference_time = np.random.normal(2.5, 0.4)
            doctor_review_time = np.random.normal(75.0, 15.0)
            cloud_total_latencies.append(transfer_time + cloud_inference_time + doctor_review_time)
            cloud_transmission_times.append(transfer_time)

        edge_processing_times = []
        edge_doctor_review_times = []
        edge_total_latencies = []
        budget_breaches = 0

        for _ in range(self.cfg.total_patients):
            quality_gate_time = np.random.normal(0.08, 0.01)
            is_rejected = np.random.rand() < self.cfg.quality_rejection_rate
            recapture_penalty = self.cfg.recapture_delay_sec if is_rejected else 0.0
            edge_ai_time = np.random.normal(1.2, 0.15)
            doctor_review_time = np.random.normal(18.5, 3.5)

            if doctor_review_time > self.cfg.clinician_review_budget_sec:
                budget_breaches += 1

            total_edge_turnaround = quality_gate_time + recapture_penalty + edge_ai_time + doctor_review_time
            edge_processing_times.append(quality_gate_time + edge_ai_time)
            edge_doctor_review_times.append(doctor_review_time)
            edge_total_latencies.append(total_edge_turnaround)

        return {
            "simulation_cohort_size": self.cfg.total_patients,
            "target_review_budget_sec": self.cfg.clinician_review_budget_sec,
            "cloud_telemedicine_baseline": {
                "avg_network_upload_sec": round(float(np.mean(cloud_transmission_times)), 2),
                "avg_total_patient_turnaround_sec": round(float(np.mean(cloud_total_latencies)), 2),
                "budget_compliance_rate": "0.0% (Exceeds 30s budget due to transmission delay)"
            },
            "edge_xai_pipeline": {
                "avg_local_ai_inference_sec": round(float(np.mean(edge_processing_times)), 2),
                "avg_doctor_review_sec": round(float(np.mean(edge_doctor_review_times)), 2),
                "avg_total_patient_turnaround_sec": round(float(np.mean(edge_total_latencies)), 2),
                "budget_compliance_rate": f"{round((1 - budget_breaches / self.cfg.total_patients) * 100, 1)}%",
                "efficiency_gain_factor": f"{round(np.mean(cloud_total_latencies) / np.mean(edge_total_latencies), 1)}x faster"
            }
        }