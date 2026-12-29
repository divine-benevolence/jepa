# Glossary

| Term | Plain meaning |
|---|---|
| **Action-conditioned (AC)** | The predictor is told which action will be taken |
| **AdaLN** | Adaptive LayerNorm. A side input, such as an action, sets each norm's scale and shift |
| **Attentive probe** | A small attention layer trained on frozen features to test what they contain |
| **CEM** | Cross-Entropy Method. Sample plans, keep the best, resample near them |
| **Collapse** | The encoder gives the same latent for everything. *Dimensional* collapse: it uses only a few directions |
| **Context / target** | The visible part / the part to be predicted |
| **EMA** | Exponential moving average. The target encoder's weights trail slowly behind the encoder's |
| **Effective rank** | How many directions of the latent space are really in use |
| **Energy** | A number for how badly two things fit. In JEPA, the prediction distance |
| **Frozen evaluation** | The pretrained network is not updated. Only a small head is trained |
| **Identifiability** | A proof that the learned latent matches the world's true hidden variables, up to a simple transform |
| **Inverse dynamics** | Guess which action led from one state to the next |
| **Isotropic Gaussian** | A round, bell-shaped cloud, equally wide in every direction |
| **Latent / embedding / representation** | The network's internal list of numbers for an input |
| **Linear probe** | A straight-line readout trained on frozen features |
| **MPC** | Model Predictive Control. Plan, do the first step, look again, replan |
| **Predictor** | The part that maps a context latent and a condition to a target latent |
| **Rollout** | Feeding the predictor its own output to imagine several steps |
| **SIGReg** | Sketched Isotropic Gaussian Regularisation. Makes a batch of latents look like a round Gaussian |
| **SSL** | Self-supervised learning. The training signal comes from the data itself |
| **Stop-gradient** | Treat a value as a constant so that learning does not flow through it |
| **Tubelet** | A video token: a small tile over a few frames, e.g. 2 × 16 × 16 |
| **VICReg** | Variance-Invariance-Covariance Regularisation, an earlier collapse guard |
| **ViT-Ti / S / B / L / H / g / G** | Vision Transformer sizes: about 5 M, 22 M, 86 M, 300 M, 630 M, 1 B, 2 B parameters. `/16` is the patch size |
| **VLA** | Vision-Language-Action model. An LLM-style network that outputs robot actions |
| **VoE** | Violation of expectation. Show something impossible and measure the model's surprise |
| **World model** | A model that predicts what happens next, given an action |
