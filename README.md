# ReID-Diff: Restormer-Enhanced Identity-Guided Diffusion for Face Restoration

ReID-Diff restores faces degraded by low light and downsampling. Its Enhancement Front-End (EFE) adapts Restormer to predict reflectance, illumination, confidence, and a residual correction. It blends a Retinex reconstruction with the directly corrected image. CodeFormer then reconstructs facial structure, and Sobel edges from the enhanced input are overlaid on that result before SUPIR refines the texture.

Nipun Yadav and Pratyush Chaudhary · Netaji Subhas University of Technology

## Notebooks

| Notebook | Contents |
| --- | --- |
| [ReID-Diff](notebooks/reid_diff.ipynb) | Camera-inspired degradation, EFE training, restoration examples, and comparisons with Zero-DCE baselines |
| [NTIRE and InvSR](notebooks/ntire_invsr.ipynb) | Additional Zero-DCE + NTIRE and Zero-DCE + InvSR runs, with per-image metrics exported as CSV |

`face_restoration_benchmark.py` is an earlier Python export of the benchmark code. Start with the notebooks for setup and evaluation.

## Running the experiments

Use a CUDA-enabled Google Colab runtime with room for the datasets and model weights. The paper used an A100. The notebooks install external code and packages in the runtime, so use a fresh session for each notebook and follow its section notes.

1. Provide your own Kaggle credentials in the runtime. EFE training uses FFHQ-256 (`xhlulu/flickrfaceshq-dataset-nvidia-resized-256px`); the 1024 px benchmarks use the FFHQ subset `tommykamaz/faces-dataset-small`. The main notebook prepares the latter in `/content/data/hr_corpus`.
2. In the ReID-Diff notebook, run the EFE model definitions and train the front end, or place a compatible `efe_latest.pt` at `/content/kaggle/working/project/checkpoints/efe_latest.pt`. The checkpoint is not included.
3. Follow the SUPIR and CodeFormer setup, then install the baselines and run the two 50-image cells under **Paper-style benchmarks**. The other notebook runs NTIRE and InvSR separately and saves their metric CSVs under `/content`.

The saved outputs record earlier runs. The main notebook samples the corpus randomly, while the supplemental notebook takes the first 50 sorted paths; an exact sample manifest for the paper tables is not included. External dependencies are not fully pinned, and the main benchmark cells use different SUPIR step counts from the paper’s 38-step configuration.

## Reported results

The draft reports the following ReID-Diff scores on two 50-image FFHQ settings with synthetic low light (factor 0.3). The degraded images are bicubically resized to 256 × 256 before restoration to 1024 × 1024.

| Degraded input | PSNR ↑ | FSIM ↑ | DISTS ↓ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| 64 × 64 | 20.30 | 0.8523 | 0.1819 | 0.5062 |
| 32 × 32 | 19.41 | 0.7892 | 0.2431 | 0.5463 |
