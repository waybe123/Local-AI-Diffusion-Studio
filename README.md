# Local AI Diffusion Studio

Train a small pixel-space denoiser from random initialization. Explore a fixed noise trajectory and compare two reverse processes with matching initial noise.

## Windows 10/11 x64

Extract the entire ZIP to a short writable path such as C:\Studios\Diffusion. Compare Get-FileHash -Algorithm SHA256 with SHA256SUMS.txt before launching LocalAIDiffusionStudio.exe. Keep the console open. Use Exit in the browser to stop the local service. Reopen saved sessions from the top menu. Open exports shows the private local directory. Use a separate directory for each installation.

The embedded Python 3.12 CPU build needs no Python or Node installation. A Microsoft Visual C++ x64 runtime may be required. First use of MNIST downloads about 11 MB from the Keras mirror. Subsequent experiments run offline. The SHA-256 check covers the complete archive. Custom folders need no download. Run only one session per directory.

## Source and packaging

Use 64-bit Python 3.12 in an isolated environment.

```powershell
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python test.py
python app.py
```

For NVIDIA training substitute torch 2.7.1+cu126 and the cu126 wheel index in a separate environment with a compatible driver. The portable CPU build cannot select CUDA. For a portable build extract the official Python 3.12.10 Windows x64 embedded runtime into a clean directory, enable import site in python312._pth and install the pinned dependencies under Lib/site-packages with pip --target. Use a machine with .NET Framework 4.x csc.exe.

```powershell
python build.py C:\build\runtime studio.zip
Get-FileHash studio.zip
# After extraction
.\LocalAIDiffusionStudio.exe --test
```

The frontend is static HTML, CSS and JavaScript served from memory on loopback. A single worker writes each run into a numbered directory. Stop is cooperative. Keep the browser open until completion. See [security](SECURITY.md) and [notices](THIRD_PARTY.md).

![Live application](screen.png)

## First experiment

Leave the folder blank for MNIST or provide one subfolder per class (20 to 10,000 files in total). Use 28 px, 8 channels and batch 8 for a CPU smoke test. For a 6 GB GPU try width 16 and batch 32 or 64. Inspect the class list in experiment details. Set the index to −1 to cycle through classes. For a saved model, enter its numeric run ID and choose zero extra steps to generate. Positive steps restore model and Adam moments with the saved configuration. Random streams restart. The epoch value is equivalent data volume sampled with replacement. A zero epoch cap leaves the step cap in charge. The training timer excludes setup and final sampling.

## Pipeline

```mermaid
graph LR
  Images --> Split --> Normalize --> Noise
  Schedule --> Noise --> UNet --> MSE --> Adam
  Adam --> Safetensors --> Sampling --> PNG
```

The training partition uses 90% of the input training files. The official test set is unused. Each update draws independent timesteps and standard Gaussian noise. With A the product of (1 − beta) through t, the input is sqrt(A) x + sqrt(1 − A) noise. The U-Net uses two average-pooling stages, residual convolutions, sinusoidal time features, optional class embeddings and concatenated skips. MSE targets noise. Validation is a noisy single minibatch estimate. Cosine uses offset 0.008, linear interpolates betas, scaled linear interpolates square roots. Inspect exported CSV curves and the forward slider. Short linear schedules can leave substantial signal at the endpoint.

Reverse steps reconstruct and clamp the clean estimate. DDIM uses zero stochastic variance. DDPM uses posterior variance (1−B)/(1−A) × (1−A/B) with B the previous retained cumulative alpha. Both support spaced timesteps. PNG strips show nine stages. Pixel diversity is the mean population standard deviation across images per pixel. Latency includes PNG writing. Peak allocated CUDA memory is cumulative within the run. No claim of cross-device determinism, class accuracy or perceptual quality. No text conditioning, attention editor, EMA, FID or KID. See [experiment results](DEVELOPMENT_STATUS.md).

