# Final paper positioning

## Principal method
Treat **A2 (contextual phase-aware U-Net)** as the proposed successful system.

## Ablation interpretation
- **A0 → A1:** tests the phase-aware package.
- **A1 → A2:** tests contextual time-frequency modeling.
- **A2 → A3:** tests estimated-SNR conditioning through FiLM.
- **A3 → A4:** tests fixed adversarial supervision.
- **A4 → A5:** tests adaptive rather than fixed adversarial weighting.

Do not describe A0→A5 as a monotonic architecture-improvement ladder. The experiments do not support that interpretation.

## Diagnostic framing
A3–A5 are retained because they identify failure mechanisms:
- SNR-estimator extrapolation/calibration under distribution shift.
- Conditioning failure when the estimated operating condition is wrong.
- Non-monotonic relationship between adversarial pressure and input SNR.

## Claims rule
A manuscript claim is allowed only when the frozen experiment or a predeclared control directly supports it. Negative or null results stay in the paper when they materially constrain the mechanism.