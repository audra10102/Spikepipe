# Spikepipe Pipeline

Preprocessing pipeline for electrophysiology data recorded with Cambridge Neurotech and Neuropixels probes. Covers HP filtering, artifact detection and curation, artifact removal, and export to Kilosort binary format.

---

## Requirements

- [Anaconda](https://www.anaconda.com/download) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html)
- [Git](https://git-scm.com/downloads)
- Windows 10/11 (pipeline has been tested on Windows only)

---

## Step 1 — Clone the repository

Open Anaconda Prompt and run:

```bash
git clone https://github.com/your-username/spikepipe-pipeline.git
cd spikepipe-pipeline
```

---

## Step 2 — Create the conda environment

This installs all required Python packages at the correct versions:

```bash
conda env create -f environment.yml
conda activate spikepipeAR
```

---

## Step 3 — Install additional packages

Some packages are not captured in the environment file and need to be installed manually:

```bash
conda activate spikepipeAR

# Install viewephys artifact browser (development branch)
git clone https://github.com/int-brain-lab/viewephys.git
cd viewephys
git checkout stim-viewer-2
pip install -e ".[dev]" --no-deps
cd ..
```

---

## Step 4 — Apply manual patches

Some third-party packages have bugs that need to be patched. Run this once after setup:

```bash
conda activate spikepipeAR
python setup_patches.py
```

This automatically fixes the following known issues:
- `spikeinterface` widgets bug causing TypeError when opening trace plots
- `viewephys` data_model bug causing ValueError with Neuropixels probe shank IDs

---

## Step 5 — Register the Jupyter kernel

```bash
conda activate spikepipeAR
python -m ipykernel install --user --name spikepipeAR --display-name "Python (spikepipeAR)"
```

All notebooks run on the `spikepipeAR` kernel.

**Optional — viewephys artifact browser kernel**

The newer viewephys artifact browser requires a separate kernel due to a Qt compatibility issue. 
If you want to use it, register the viewephys kernel too:

```bash
conda activate viewephys
python -m ipykernel install --user --name viewephys --display-name "Python (viewephys)"
```

The viewephys browser notebook (`artifact_browser_camb_v4_viewephys.ipynb`) should then be opened 
with the `viewephys` kernel. All other notebooks use `spikepipeAR`.

## Step 7 — Launch Jupyter

```bash
conda activate spikepipeAR
jupyter lab
```

---

## Notebook overview

| Notebook | Description | Kernel |
|---|---|---|
| `artifact_browser_camb.ipynb` | Full preprocessing pipeline for Cambridge Neurotech probes | spikepipeAR |
| `artifact_browser_npx.ipynb` | Full preprocessing pipeline for Neuropixels probes | spikepipeAR |
| `artifact_browser_shortcut.ipynb` | Jump straight to artifact curation and export (run after full pipeline) | spikepipeAR |
| `viewephys_browser.ipynb` | Viewephys artifact browser (alternative browser, Neuropixels only) | viewephys |
| `get_clip_csv_CAMB.ipynb` | Recover clip.csv for Cambridge Neurotech sessions | spikepipeAR |
| `get_clip_csv_NPX.ipynb` | Recover clip.csv for Neuropixels sessions | spikepipeAR |
| `export_to_ks.ipynb` | Export a single split directly to Kilosort format | spikepipeAR |
| `unit_counts.ipynb` | Count good/MUA/noise/unsorted units after Kilosort + Phy curation | spikepipeAR |

---

## Usage

### Cambridge Neurotech pipeline

1. Open `artifact_browser_camb.ipynb` with the `spikepipeAR` kernel
2. Run **Step 2 (Discover)** to see what experiments and recordings exist
3. Fill in `anim_name`, `session`, `expt_name`, `recording_name` in **Step 3 (Config)**
4. Run all cells from top to bottom
5. When prompted by the artifact browser, curate artifacts and save
6. Run from **Step 11** onwards to remove artifacts and export

### Neuropixels pipeline

1. Open `artifact_browser_npx.ipynb` with the `spikepipeAR` kernel
2. Run **Step 2 (Discover)** to see what experiments and recordings exist
3. Fill in `anim_name`, `session`, `expt_name`, `recording_name`, `selected_stream` in **Step 3 (Config)**
4. Run all cells from top to bottom — HP filter is saved automatically and skipped on re-runs
5. For artifact curation, open `viewephys_browser.ipynb` with the `viewephys` kernel
6. Once both streams are curated, run from **Step 12** onwards to collate and export

### Returning to a session

Use `artifact_browser_shortcut.ipynb` to skip straight to artifact curation without rerunning preprocessing. Just set `anim_name`, `session` and `selected_stream` at the top.

---

## Folder structure

Raw data should be organised as follows:
