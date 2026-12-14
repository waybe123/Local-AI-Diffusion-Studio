# v1.0.0 · Lavender / Obsidian

Windows 11 Pro, i7-12700H, RTX 3060 Laptop 6 GB, PyTorch 2.7.1+cu126. MNIST, cosine 100, class conditioning, width 16, 28 px, AdamW 0.001, batch 64, seed 42. Run benchmark.py and resume its ID with 5,000 more steps. Each segment resets the random streams, repeating some batches. 70,065 parameters, 284,668 bytes in Safetensors.

| Update | Train MSE | Validation MSE | Segment seconds |
|---|---:|---:|---:|
|1|0.94769|0.88504|—|
|3000|0.06176|0.04784|47.85|
|8000|0.04702|0.03281|86.60|

![Loss](evidence/loss.svg)

Initial DDIM, final DDIM, final DDPM (classes 0 through 9)

![Initial](evidence/initial.png)
![DDIM](evidence/DDIM.png)
![DDPM](evidence/DDPM.png)

50 reverse steps, ten images, same seed. DDIM took 0.2665 s and DDPM 0.2970 s. Peak tensor allocation was 78.4 MB, excluding driver and context. Some digits remain malformed or do not match their requested class. No independent classifier evaluation. The screenshot shows the resumed segment, so its before row is step 3000.

Passed CPU gradient, forward arithmetic, schedule, cancellation at sampling, reload and seeded PNG equality tests from the extracted Windows executable. Also exercised the live browser form and inspected the generated images. Windows 10, mixed precision, large custom folders and interruption during writes remain unverified. Only MNIST is built in. Fixed residual topology, no automatic tuning or separate class consistency report. Training duration is a soft limit.
