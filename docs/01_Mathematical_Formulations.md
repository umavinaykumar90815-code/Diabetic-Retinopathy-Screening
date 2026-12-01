# Mathematical and engineering formulations

This note describes calculations implemented in the repository. Numeric thresholds and simulation assumptions are engineering defaults, not clinically validated decision boundaries.

## 1. Optical capture gate

For a BGR fundus image converted to grayscale \(I\) with dimensions \(H\times W\):

\[
S_{\text{focus}}=\operatorname{Var}(\nabla^2 I)
=\frac{1}{HW}\sum_{x,y}\left(\nabla^2 I(x,y)-\overline{\nabla^2 I}\right)^2
\]

\[
\mu_I=\frac{1}{HW}\sum_{x,y}I(x,y),\qquad
C_{\mathrm{RMS}}=\sqrt{\frac{1}{HW}\sum_{x,y}(I(x,y)-\mu_I)^2}
\]

`backend/safety_engine.py` accepts a capture only when:

\[
S_{\text{focus}}\ge100,\qquad 35\le\mu_I\le220,\qquad C_{\mathrm{RMS}}\ge25.
\]

OpenCV's grayscale pixel scale is \([0,255]\). Rejected captures include failed checks and operator guidance in English, Hindi, and Telugu. CLAHE enhancement and largest-field-of-view circular masking are applied only after the gate.

## 2. Cumulative ordinal ICDR head

The EfficientNet-B4 encoder and concept heads are an architecture, not a trained model. The classifier returns no clinical output unless a compatible, locally trained checkpoint has been provided.

For feature vector \(z\), concept probability vector \(c=\sigma(W_cz+b_c)\), and a learned scalar severity score \(s=f(c)\), four monotonically ordered thresholds \(\tau_0<\dots<\tau_3\) define. The severity head receives only the predicted concepts; it cannot bypass the concept bottleneck:

\[
q_k=P(Y>k\mid x)=\sigma(s-\tau_k),\quad k\in\{0,1,2,3\}
\]

\[
p_0=1-q_0,\quad p_k=q_{k-1}-q_k\ (1\le k\le3),\quad p_4=q_3.
\]

The model uses \(\tau_k=\tau_0+\sum_{j=1}^k\operatorname{softplus}(\delta_j)\) to preserve ordering. The class probabilities are normalized for floating-point stability. A checkpoint's training labels, calibration and performance are external responsibilities.

## 3. Predictive entropy and attribution

For the five class probabilities \(p_c\):

\[
H(p)=-\sum_{c=0}^{4}p_c\log(\max(p_c,10^{-12})).
\]

This is predictive entropy; it is **not** by itself a calibrated epistemic-uncertainty estimate.

The visual explanation targets the final convolutional map \(A^k\) and uses the class score \(Y=\log(p_c)\). Since this architecture applies global average pooling before its concept head, each pooled feature is \(v_k=(HW)^{-1}\sum_{i,j}A^k_{ij}\). The code computes the first, second, and third derivatives of \(Y\) with respect to the scalar severity score using autograd. It then applies the exact chain rule through sigmoid concepts and the linear severity head to obtain derivatives with respect to each \(v_k\). For \(N=HW\):

\[
\frac{\partial^rY}{\partial(A^k_{ij})^r}
=\frac{1}{N^r}\frac{\partial^rY}{\partial(v_k)^r},\qquad r\in\{1,2,3\}.
\]

Those derivatives are used in the Grad-CAM++ weighting equation:

\[
\alpha^k_{ij}=\frac{\partial^2Y/\partial(A^k_{ij})^2}
{2\partial^2Y/\partial(A^k_{ij})^2+
\left(\sum_{a,b}A^k_{ab}\right)\partial^3Y/\partial(A^k_{ij})^3+\epsilon},
\quad
w_k=\sum_{i,j}\alpha^k_{ij}\operatorname{ReLU}\left(\frac{\partial Y}{\partial A^k_{ij}}\right),
\]

\[
L^c=\operatorname{ReLU}\left(\sum_k w_k A^k\right).
\]

The spatial derivative expansion relies on the documented global-average-pooling architecture. Heatmaps are model attribution visualizations, not lesion segmentation or causal explanations. Pixel masks are unavailable unless a separately trained four-channel U-Net checkpoint is configured.

## 4. Discrete-event PHC queue

The simulation runs two seeded scenarios for the same cohort assumptions. Inter-arrival time is exponential with mean \(60\lambda\) seconds when \(\lambda\) is the mean interval in minutes. Inference and review durations are normal random variables clipped at zero. Image upload is deterministic:

\[
T_{\text{upload}}=\frac{S_{\mathrm{KB}}\cdot 8}{B_{\mathrm{kbps}}}
=\frac{1800\cdot8}{256}=56.25\text{ s}.
\]

For each patient, the clinician-ready time is arrival + quality-gate time + any recapture delay + network transfer (cloud only) + inference. One FCFS clinician queue schedules reviews. Review-budget compliance is the fraction with review duration \(\le30\) seconds; upload latency and queue wait are reported separately and are not incorrectly counted as clinician review time.

The Python implementation uses Python's seeded `random` generator. The MATLAB export uses MATLAB's `rng`; it has matching scenario parameters and queue logic, but the two runtimes do not promise bit-for-bit identical random draws.

## 5. FHIR representation and PDF

The API produces a draft FHIR R4 `Bundle` with `DiagnosticReport`, `Observation` and `Patient` resources, LOINC code `89083-0`, and a general SNOMED CT diabetic-retinopathy code for positive model grades. This is a demonstration payload, not a validated ABDM implementation guide profile or an ABHA-connected service. No ABHA identifier is invented when the operator leaves it blank.

## 6. Reproducibility checks

From the repository root, activate an environment with `backend/requirements.txt`, then run:

```powershell
python -m unittest discover -s backend/tests -v
python -m py_compile backend/main.py backend/safety_engine.py backend/simulink_capacity_model.py backend/report_generator.py pipelines/preprocess_dataset.py
```

Quality-gate calculations and simulation outputs are reproducible locally. Neural probabilities, Grad-CAM maps, concept outputs and lesion masks require independently trained and validated weights; this repository intentionally does not generate synthetic medical predictions.
