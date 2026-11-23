# Reuse EMG preprocessing with your model

The two recipes act on raw EMG in the dataset before the log spectrogram.
They work with models that accept the original emg2qwerty feature layout.
Use your own architecture, training settings, and dataset directory.

| Pipeline | Hydra option | Where it runs |
| --- | --- | --- |
| Original | `transforms=log_spectrogram` | Original train, validation, and test pipelines |
| Gain augmentation | `transforms=gain_augmentation` | Adds random gain during training only |
| Low-pass filtering | `transforms=lowpass_300hz` | Adds the same filter to train, validation, and test |

## Run from the repository root

Activate your project's Python environment and point `EMG_DATA` to the folder
that directly contains the HDF5 files. If you already have a working training
command, keep your model and training arguments, then add one `transforms=...`
option from the table and choose a fresh run directory. For example, this
command uses the group's Transformer with gain augmentation:

```bash
EMG_DATA="$HOME/downloaded_data"

python -m emg2qwerty.train --config-name base \
  model=transformer_ctc transforms=gain_augmentation \
  "dataset.root=$EMG_DATA" \
  "hydra.run.dir=$PWD/logs/preprocessing/transformer/gain_augmentation"
```

To compare all three pipelines, run the following loop in place of the single
command above. Substitute your own model config name and keep the same training
overrides for each run.

```bash
EMG_DATA="$HOME/downloaded_data"

for pipeline in log_spectrogram gain_augmentation lowpass_300hz; do
  python -m emg2qwerty.train --config-name base \
    model=transformer_ctc "transforms=$pipeline" \
    "dataset.root=$EMG_DATA" \
    "hydra.run.dir=$PWD/logs/preprocessing/transformer/$pipeline" || break
done
```

Use this recipe with `model=transformer_ctc` once the Transformer config and
implementation are in your checkout. Compare within the same architecture with
matched data splits, seeds, and training settings. Evaluate saved weights with
the same pipeline used to train them.

## What each method changes

- **Gain augmentation** samples one shared gain and one independent gain per
  electrode, each uniform from -1.5 to +1.5 dB. It multiplies the waveform by
  `10 ** ((shared_gain_db + channel_gain_db) / 20)` and holds the sampled gain
  constant through each training window. Validation and test inputs use the
  original log spectrogram pipeline.
- **Low-pass filtering** uses a fourth-order Butterworth filter at 300 Hz on
  each channel of the 2000 Hz waveform. It filters forward and backward before
  spectrogram extraction. This is offline preprocessing and uses future samples.

Both methods keep the raw sample count and channel order. The input to the
transform is one window shaped `(raw_time, 2, 16)`. A batched log spectrogram
has shape `(frames, batch, 2, 16, 33)`. If your architecture uses raw EMG or a
different frontend, use `RandomChannelGain` or `LowPassFilter` from
`emg2qwerty.transforms` on each waveform window before your frontend. Apply
gain only in the training data pipeline. Apply filtering on the CPU before
batching and keep the filter settings identical for evaluation.

The transform implementations are in `emg2qwerty/transforms.py`. Their defaults
are in `config/transforms/gain_augmentation.yaml` and
`config/transforms/lowpass_300hz.yaml`.

In the TDS comparison on the official 16/1/1 split (150 epochs, seed 1501),
validation CER was **19.008% original**, **19.428% gain**, and **21.998% low-pass**.
The original pipeline performed best in that run. Other architectures can be
compared independently using the options above.
