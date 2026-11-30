# Can a U-Net Make a Sad Voice Sound Happier?

**Alejandro Martinez Ferreira — Insper, Machine Learning Project 3**

This project explores whether a neural network can edit the emotion of an **existing** spoken sentence without generating new words.

## Method

A sad recording from the [CREMA-D dataset](https://github.com/CheyneyComputerScience/CREMA-D) is transformed into a Mel spectrogram, pitch (F0) and energy features. A small 1D U-Net trained in PyTorch predicts **local pitch changes**. Praat/PSOLA applies the adjustments to the original speech waveform, which helps preserve voice naturalness.

`SAD audio → Mel spectrogram + F0 + energy → 1D U-Net → pitch corrections → PSOLA → edited audio`

The U-Net **takes** a spectrogram as part of its input; it does **not** generate a new spectrogram or synthesize new words. The real HAPPY recording is used as a supervision/evaluation target, never as a test-time input.

## Dataset and evaluation

- 329 matched SAD/HAPPY pairs, same actor and sentence.
- 231 training pairs, 47 validation pairs, 51 test pairs.
- Speaker-independent split: 63 training, 14 validation, 14 test actors.
- Adam optimizer, Smooth L1 loss and early stopping; selected checkpoint after seven training epochs.
- The baseline uses the **same average pitch shift and PSOLA synthesis** as the U-Net; only the learned local pitch variation differs.

| Test metric (semitones) | Fixed-shift baseline | U-Net |
|---|---:|---:|
| Pitch correction MAE | 2.505 | **2.469** |
| Local pitch-shape MAE | 2.001 | **1.965** |

The U-Net improves numerical pitch error by about **1.4%**. This does not establish that listeners hear a clearer or happier emotion. A formal blinded listening evaluation was **not completed**, and the final project does not claim it was.

## Run in Colab

1. Open [the final notebook](notebooks/Project3_CREMA_D_Emotion_Conversion_FINAL.ipynb) in Google Colab.
2. Select a T4 GPU if available.
3. Run the notebook from top to bottom; it obtains CREMA-D data and installs needed packages.
4. It saves training/validation/test metrics, a checkpoint and a selection of comparison WAVs.

The notebook is the source of truth for the preprocessing, split and training procedure. Short examples are derived from CREMA-D and must be attributed to the original dataset.

## Files

- `notebooks/`: Python experiment in an editable Colab notebook
- `results/`: numerical metrics, configuration and notes
- `figures/`: learning curve and F0 examples
- `samples/`: examples of original SAD, fixed-pitch baseline, U-Net output and original HAPPY, if included
- `model/`: PyTorch checkpoint, if included
- `report/`: project report and video script, if included

## Limitations

CREMA-D contains acted emotions and a small set of sentence types. Pitch alone cannot model speech rhythm, emphasis, intensity or voice quality. The test split is speaker-disjoint, but acoustic alignment and F0 extraction are imperfect. Small MAE gains may not correspond to a perceptual benefit.

## References

- Cao et al. (2014), *CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset*, DOI [10.1109/TAFFC.2014.2336244](https://doi.org/10.1109/TAFFC.2014.2336244)
- Ronneberger et al. (2015), *U-Net: Convolutional Networks for Biomedical Image Segmentation*, [arXiv](https://arxiv.org/abs/1505.04597)
- [Parselmouth documentation](https://parselmouth.readthedocs.io/en/latest/examples/pitch_manipulation.html)

**Author:** Alejandro Martinez Ferreira
