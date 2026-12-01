# Mathematical & Engineering Formulations (Presentation Proof)

## 1. Pre-Flight Optical Quality Gate (`backend/safety_engine.py`)
Every captured fundus frame $I$ is converted to grayscale $I_{gray}$ and evaluated prior to neural inference:
* **Focus Sharpness Score (Laplacian Variance):**
  $$S_{focus} = \text{Var}(\nabla^2 I_{gray}) = \frac{1}{HW} \sum_{x,y} \left(\nabla^2 I_{gray}(x,y) - \mu_{\nabla^2}\right)^2$$
  *Rejection Rule:* $S_{focus} < 100.0 \implies \text{REJECT}$ (Motion blur or out-of-focus capture).
* **Illumination Bounds:**
  $$\mu_{luma} = \frac{1}{HW} \sum_{x,y} I_{gray}(x,y) \in [35.0, 220.0]$$

## 2. Grad-CAM++ Pixel-Wise Lesion Attribution (`backend/main.py`)
Grad-CAM++ computes pixel-level weights $\alpha_{ij}^{kc}$ using second- and third-order partial derivatives of the class score $Y^c$ with respect to the final EfficientNet-B4 convolutional feature maps $A^k$:
$$\alpha_{ij}^{kc} = \frac{\frac{\partial^2 Y^c}{(\partial A_{ij}^k)^2}}{2\frac{\partial^2 Y^c}{(\partial A_{ij}^k)^2} + \sum_{a,b} A_{ab}^k \left(\frac{\partial^3 Y^c}{(\partial A_{ij}^k)^3}\right)}$$
$$w_k^c = \sum_{i,j} \alpha_{ij}^{kc} \cdot \text{ReLU}\left(\frac{\partial Y^c}{\partial A_{ij}^k}\right), \quad L_{\text{Grad-CAM++}}^c = \text{ReLU}\left(\sum_k w_k^c A^k\right)$$

## 3. Epistemic Uncertainty Calibration (`POST /api/v1/debug-calculations`)
Using Shannon Predictive Entropy across the 5 ICDR softmax probabilities $p_0, \dots, p_4$:
$$H(p) = -\sum_{c=0}^{4} p_c \log(p_c + \epsilon)$$
Cases with $H(p) > 1.10$ or $\max(p_c) < 0.80$ on borderline grades trigger a specialist tele-ophthalmology review flag.

## 4. Rural PHC Capacity & Latency Model (`backend/simulink_capacity_model.py`)
For an uncompressed fundus capture of $S = 1800\text{ KB}$ ($14,400\text{ kb}$) over rural 2G/3G uplink bandwidth $B = 256\text{ kbps}$:
$$T_{\text{upload}} = \frac{1800 \times 8}{256} = 56.25\text{ seconds}$$
Running EfficientNet-B4 + Grad-CAM++ locally at the PHC edge ($T_{\text{edge}} \approx 1.28\text{ s}$) cuts total turnaround time from $\sim 133.8\text{ s}$ (cloud baseline) to $\sim 22.8\text{ s}$, keeping clinician review well within the $\le 30\text{ s}$ budget.