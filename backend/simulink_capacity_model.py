from __future__ import annotations

import heapq
import random
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PHCConfig:
    total_patients: int = 100
    arrival_interval_mean_min: float = 6.0
    quality_rejection_rate: float = 0.12
    recapture_delay_sec: float = 25.0
    clinician_review_budget_sec: float = 30.0
    network_bandwidth_kbps: float = 256.0
    fundus_image_size_kb: float = 1800.0
    cloud_inference_mean_sec: float = 2.5
    cloud_inference_std_sec: float = 0.4
    edge_inference_mean_sec: float = 1.2
    edge_inference_std_sec: float = 0.15
    clinician_review_mean_sec: float = 18.5
    clinician_review_std_sec: float = 3.5
    seed: int = 42

    def __post_init__(self) -> None:
        if self.total_patients <= 0:
            raise ValueError("total_patients must be positive.")
        if self.arrival_interval_mean_min <= 0 or self.network_bandwidth_kbps <= 0:
            raise ValueError("Arrival interval and network bandwidth must be positive.")
        if self.fundus_image_size_kb <= 0 or self.clinician_review_budget_sec <= 0:
            raise ValueError("Image size and clinician review budget must be positive.")
        if not 0 <= self.quality_rejection_rate <= 1:
            raise ValueError("quality_rejection_rate must be between zero and one.")


def _positive_normal(rng: random.Random, mean: float, deviation: float) -> float:
    return max(0.0, rng.gauss(mean, deviation))


def _simulate_queue(
    cfg: PHCConfig, *, cloud: bool, rng: random.Random
) -> dict[str, Any]:
    upload_seconds = (
        cfg.fundus_image_size_kb * 8 / cfg.network_bandwidth_kbps if cloud else 0.0
    )
    ready_events: list[tuple[float, int, float, float, float]] = []
    current_arrival = 0.0
    for patient_number in range(cfg.total_patients):
        if patient_number:
            current_arrival += rng.expovariate(
                1.0 / (60.0 * cfg.arrival_interval_mean_min)
            )
        quality_gate_seconds = _positive_normal(rng, 0.08, 0.01)
        recapture_seconds = (
            cfg.recapture_delay_sec
            if rng.random() < cfg.quality_rejection_rate
            else 0.0
        )
        if cloud:
            inference_seconds = _positive_normal(
                rng, cfg.cloud_inference_mean_sec, cfg.cloud_inference_std_sec
            )
        else:
            inference_seconds = _positive_normal(
                rng, cfg.edge_inference_mean_sec, cfg.edge_inference_std_sec
            )
        triage_ready = (
            current_arrival
            + quality_gate_seconds
            + recapture_seconds
            + upload_seconds
            + inference_seconds
        )
        review_seconds = _positive_normal(
            rng, cfg.clinician_review_mean_sec, cfg.clinician_review_std_sec
        )
        heapq.heappush(
            ready_events,
            (
                triage_ready,
                patient_number,
                review_seconds,
                current_arrival,
                inference_seconds,
            ),
        )

    clinician_available_at = 0.0
    waits: list[float] = []
    reviews: list[float] = []
    inference_times: list[float] = []
    turnarounds: list[float] = []
    for triage_ready, _, review_seconds, arrival, inference_seconds in sorted(
        ready_events
    ):
        review_started = max(triage_ready, clinician_available_at)
        clinician_available_at = review_started + review_seconds
        waits.append(review_started - triage_ready)
        reviews.append(review_seconds)
        inference_times.append(inference_seconds)
        turnarounds.append(clinician_available_at - arrival)

    return {
        "avg_network_upload_sec": round(upload_seconds, 2),
        "avg_inference_sec": round(sum(inference_times) / len(inference_times), 2),
        "avg_clinician_queue_wait_sec": round(sum(waits) / len(waits), 2),
        "avg_doctor_review_sec": round(sum(reviews) / len(reviews), 2),
        "avg_total_patient_turnaround_sec": round(sum(turnarounds) / len(turnarounds), 2),
        "review_budget_compliance_rate": round(
            sum(review <= cfg.clinician_review_budget_sec for review in reviews)
            / len(reviews)
            * 100,
            1,
        ),
        "review_budget_breaches": sum(
            review > cfg.clinician_review_budget_sec for review in reviews
        ),
        "maximum_queue_wait_sec": round(max(waits), 2),
    }


class RuralCapacityTwin:
    def __init__(self, config: PHCConfig | None = None) -> None:
        self.cfg = config or PHCConfig()

    def run_simulation(self) -> dict[str, Any]:
        cloud = _simulate_queue(
            self.cfg, cloud=True, rng=random.Random(self.cfg.seed)
        )
        edge = _simulate_queue(
            self.cfg, cloud=False, rng=random.Random(self.cfg.seed)
        )
        cloud_turnaround = cloud["avg_total_patient_turnaround_sec"]
        edge_turnaround = edge["avg_total_patient_turnaround_sec"]

        return {
            "simulation_cohort_size": self.cfg.total_patients,
            "target_review_budget_sec": self.cfg.clinician_review_budget_sec,
            "parameters": asdict(self.cfg),
            "cloud_telemedicine_baseline": {
                **cloud,
                "budget_compliance_rate": f"{cloud['review_budget_compliance_rate']}%",
            },
            "edge_xai_pipeline": {
                **edge,
                "avg_local_ai_inference_sec": edge["avg_inference_sec"],
                "budget_compliance_rate": f"{edge['review_budget_compliance_rate']}%",
                "efficiency_gain_factor": (
                    f"{cloud_turnaround / edge_turnaround:.1f}x faster"
                    if edge_turnaround
                    else "N/A"
                ),
            },
            "assumptions": [
                "Single first-come, first-served clinician review queue.",
                "Exponential patient inter-arrival times; review/inference durations are normal and clipped at zero.",
                "Budget compliance measures clinician review duration, not upload or queue delay.",
                "Cloud upload uses decimal kilobits: image_size_kb * 8 / bandwidth_kbps.",
            ],
        }

    def matlab_script(self) -> str:
        cfg = self.cfg
        return f"""% Rural PHC capacity twin - runnable MATLAB discrete-event approximation
% Parameters match backend/simulink_capacity_model.py (random streams differ).
rng({cfg.seed});
nPatients = {cfg.total_patients};
meanArrivalIntervalSec = {cfg.arrival_interval_mean_min * 60:.6f};
qualityRejectionRate = {cfg.quality_rejection_rate:.6f};
recaptureDelaySec = {cfg.recapture_delay_sec:.6f};
reviewBudgetSec = {cfg.clinician_review_budget_sec:.6f};
bandwidthKbps = {cfg.network_bandwidth_kbps:.6f};
imageSizeKB = {cfg.fundus_image_size_kb:.6f};
cloudInferenceMeanSec = {cfg.cloud_inference_mean_sec:.6f};
cloudInferenceStdSec = {cfg.cloud_inference_std_sec:.6f};
edgeInferenceMeanSec = {cfg.edge_inference_mean_sec:.6f};
edgeInferenceStdSec = {cfg.edge_inference_std_sec:.6f};
reviewMeanSec = {cfg.clinician_review_mean_sec:.6f};
reviewStdSec = {cfg.clinician_review_std_sec:.6f};

arrival = cumsum([0; -meanArrivalIntervalSec .* log(max(rand(nPatients-1,1), realmin))]);
uploadSec = imageSizeKB * 8 / bandwidthKbps;
cloudReady = arrival + max(0, 0.08 + 0.01.*randn(nPatients,1)) + ...
    (rand(nPatients,1) < qualityRejectionRate).*recaptureDelaySec + ...
    uploadSec + max(0, cloudInferenceMeanSec + cloudInferenceStdSec.*randn(nPatients,1));
edgeReady = arrival + max(0, 0.08 + 0.01.*randn(nPatients,1)) + ...
    (rand(nPatients,1) < qualityRejectionRate).*recaptureDelaySec + ...
    max(0, edgeInferenceMeanSec + edgeInferenceStdSec.*randn(nPatients,1));
reviewSec = max(0, reviewMeanSec + reviewStdSec.*randn(nPatients,1));

cloud = simulateClinicianQueue(cloudReady, reviewSec, arrival, reviewBudgetSec);
edge = simulateClinicianQueue(edgeReady, reviewSec, arrival, reviewBudgetSec);
fprintf('Cloud upload: %.2f sec; mean turnaround: %.2f sec; review budget compliance: %.1f%%\\n', ...
    uploadSec, cloud.meanTurnaroundSec, cloud.reviewCompliancePct);
fprintf('Edge mean inference: %.2f sec; mean turnaround: %.2f sec; review budget compliance: %.1f%%\\n', ...
    edgeInferenceMeanSec, edge.meanTurnaroundSec, edge.reviewCompliancePct);

function result = simulateClinicianQueue(readyAt, reviewSec, arrival, budgetSec)
    [readyAt, order] = sort(readyAt);
    reviewSec = reviewSec(order);
    arrival = arrival(order);
    n = numel(readyAt);
    waitSec = zeros(n,1);
    finishAt = zeros(n,1);
    clinicianFreeAt = 0;
    for k = 1:n
        startAt = max(readyAt(k), clinicianFreeAt);
        waitSec(k) = startAt - readyAt(k);
        finishAt(k) = startAt + reviewSec(k);
        clinicianFreeAt = finishAt(k);
    end
    result.meanTurnaroundSec = mean(finishAt - arrival);
    result.meanQueueWaitSec = mean(waitSec);
    result.reviewCompliancePct = 100 * mean(reviewSec <= budgetSec);
end
"""
