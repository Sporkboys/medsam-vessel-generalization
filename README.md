# Frozen or adapted? MedSAM and a small U-Net for retinal vessels

Code and results for the preprint [arXiv:2612.46131](https://arxiv.org/abs/2612.46131). We train on one retinal dataset (FIVES) and test on four others, without adapting to them.

**Question.** Does the medical foundation model MedSAM segment retinal vessels better than a small U-Net on images from new cameras?

**Answer.** It depends on the encoder. MedSAM with a frozen encoder was weaker than an image-only U-Net on every dataset. MedSAM with LoRA in the encoder was the best model on HRF, the final test. On the other three external datasets, the image-only U-Net was very close to it and about 35 times faster.

## Main results

Mean of three seeds, scored against the full-size labels.

| Model | clDice: DRIVE | STARE | CHASE_DB1 | HRF | Time per image (L4 GPU) |
|---|---|---|---|---|---|
| MedSAM, frozen encoder | 0.801 | 0.876 | 0.813 | 0.760 | 3.92 s |
| **MedSAM, LoRA encoder** | **0.823** | **0.886** | **0.857** | **0.796** | 4.16 s |
| U-Net (image + Frangi map) | 0.814 | 0.876 | 0.832 | 0.756 | 0.12 s |
| U-Net (image only) | 0.816 | **0.886** | 0.854 | 0.764 | 0.12 s |

The planned evaluation used images and labels resized to 768 pixels. Resizing broke the thin vessels in the HRF labels, so we added the full-size evaluation **after HRF was opened**. Both evaluations support the same conclusions, and both are in `results/`.

![Results on five datasets at 768 pixels](results/figures/F1_models.png)

## Quick start: check the numbers without a GPU

This rebuilds the main tables and the two main tests from the saved scores. You need Python, but no images and no GPU.

```bash
pip install numpy pandas scipy matplotlib
python scripts/check_results.py    # main tables and tests, printed on the screen
python scripts/make_tables.py      # all number tables of the paper, as LaTeX
python scripts/make_figures.py     # all charts of the paper, as PDF and PNG
```

Two figures need images or model checkpoints from your Google Drive. Draw them in Colab after notebook 06:

```bash
python scripts/make_image_figures.py /content/drive/MyDrive/topo_tta_medsam
```

## The paper

The LaTeX source is in `paper/`. Run `latexmk -pdf main.tex` in that folder, or upload the folder to Overleaf. The appendix reports every earlier experiment, including those that did not work, and lists our mistakes.

| Figure | Made by |
|---|---|
| 1 (models) | `paper/figures/pipeline.tex` (TikZ), with pictures from `make_pipeline_tiles.py` |
| 2, 4, 5, 6 | `make_figures.py`: `fig1`, `fig2`, `fig5`, `fig4` |
| 3 (typical HRF image) | `make_image_figures.py` |
| A1 to A6 | `make_figures.py`: `figA1` to `figA6` |
| A7 (training) | `make_image_figures.py` |

## Run the experiments again

The notebooks are made for Google Colab and save everything to `MyDrive/topo_tta_medsam/`. If Colab disconnects, choose **Run all** again and the work continues.

1. **Get the data.** See [Data](#data). DRIVE must be uploaded by hand.
2. **Open a notebook.** In [Colab](https://colab.research.google.com), choose `File > Open notebook > GitHub`, then paste the address of this repository.
3. **Choose a GPU.** Use `Runtime > Change runtime type`. We used an L4. Notebook 07 needs only a CPU.
4. **Run the notebooks in this order,** with the same Google account: **02, 04, 05, 06, 07**. Each one loads models or results from earlier ones.

Notebooks 01 and 03 are not needed for the final results. Notebook 03 needs the model from notebook 02.

| Notebook | What it does | What we learned |
|---|---|---|
| `01_pilot_test_time_adaptation` | Adapts MedSAM to each test image with topology losses | No clear gain over flip averaging and deleting small pieces |
| `02_gap_repair` | Finds broken vessels and asks MedSAM to repair them | Needed a fairer test (03) |
| `03_fair_test_of_reprompting` | Tests whether asking MedSAM again helps to choose gaps | No benefit was shown |
| `04_repair_on_any_model` | Tests gap repair on MedSAM and on a U-Net | Mainly helps the model with more gaps |
| `05_poor_image_test` | Damages the images and gives both models equal training | Repair did not become more useful. Missing vessels were the main problem |
| `06_final_experiments` | Adds LoRA MedSAM and the image-only U-Net, then opens HRF once | Main results of the paper |
| `07_full_size_scoring` | Scores the saved predictions against the full-size labels | Same conclusions |

To check that a GPU notebook (01 to 06) works before a real run, set `SMOKE_TEST = True` in the first code cell. It then uses fake images, so those scores mean nothing.

## Data

The datasets are not in this repository. Please get them from their owners and follow their terms.

| Dataset | Use | Images | Source |
|---|---|---|---|
| FIVES | Training and settings | 400 + 80 | https://doi.org/10.1038/s41597-022-01564-3 |
| DRIVE | External test | 20 | https://drive.grand-challenge.org/ |
| STARE | External test | 20 | http://cecas.clemson.edu/~ahoover/stare/probing |
| CHASE_DB1 | External test | 28 | https://blogs.kingston.ac.uk/retinal/chasedb1 |
| HRF | Final test, opened once | 45 | https://www5.cs.fau.de/research/data/fundus-images/ |

- **DRIVE:** put the zip file in `MyDrive/topo_tta_medsam/raw/DRIVE/`. We used the 20 images that have a public manual label.
- **The others:** the notebooks try to download them. If a download fails, the notebook prints the folder where you should put the file.

## Files

```
notebooks/   the seven notebooks, without outputs
results/     scores, tables and settings of each version (v1 to v7)
results/figures/   the figures as the notebooks drew them
scripts/     check_results.py, make_tables.py, make_figures.py, make_image_figures.py, make_pipeline_tiles.py
paper/       LaTeX source, tables, figures and the compiled PDF
```

The plan that was fixed before HRF was opened is in `results/v6/v6_HRF_LOCK_d224a5b6.json`. It holds the models, the settings, the main score and the two main comparisons.

Column names in the result files:

- `medsam_fair` is MedSAM with a frozen encoder, `medsam_lora` has the LoRA encoder, `unet` uses the image and the Frangi map, and `unet_image` uses the image only.
- `base` means after the simple clean-up, and `raw` means before it.
- `b0_err` is the Betti-0 error. In `results/v6`, do not use it for HRF, because the resized labels are broken.

The trained weights are not included.

## Limits

- One training dataset, and one label set for each test dataset.
- DRIVE, STARE and CHASE_DB1 were used while the project was developed. Only HRF was kept until the end.
- The plan was fixed in a file before HRF was opened, but it was not registered publicly.
- MedSAM always received prompts made from the Frangi map.
- nnU-Net and full fine-tuning of MedSAM were not tested.
- This is research code. It is not a medical device.

## AI use

Claude (Anthropic) was used to help plan the experiments, write the code, interpret the results and draft the text. The author ran the experiments and takes full responsibility for the content.

## Citation and licence

If you use this work, please cite:

```bibtex
@misc{piboonthummasak2026frozenadaptedmedsamsmall,
      title={Frozen or Adapted? MedSAM and a Small U-Net for Retinal Vessel Segmentation on Unseen Datasets},
      author={Thanadon Piboonthummasak},
      year={2026},
      eprint={2612.46131},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.46131},
}
```

The code is released under the MIT License (see `LICENSE`). The HRF example images keep their own licence.

This work uses [MedSAM](https://huggingface.co/wanglab/medsam-vit-base). Please also cite MedSAM, clDice and every dataset that you use. The example images in `results/figures/` (`00_hrf_check.png` and `F4_typical_HRF.png`) and in `paper/figures/` (`fig3_typical_hrf.png` and `tile_*.png`) come from the HRF dataset (Budai et al., 2013, https://doi.org/10.1155/2013/154860).
