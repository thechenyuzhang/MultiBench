# Where should language, audio and vision meet in a sentiment model?

**MAS.S60 How2AI** · Michelle Kim, Summer and Chenyu Zhang · Based on [MultiBench](https://cmu-multicomp-lab.github.io/multibench/)

Imagine someone saying “That went well” in a flat voice. A sentiment model could combine the words and delivery at each time step, or learn a representation of each stream first. This course project uses the MultiBench framework to examine where those representations meet.

## Course experiment and repository scope

I used the benchmark's sentiment pipelines on CMU-MOSI in a Colab environment and packaged model weights for later comparison. The course project also contains code for other datasets. To repeat a particular experiment, begin by matching its input representation to the actual loader used in that run.

A useful experiment record contains the input feature widths, the sample IDs assigned to each split, the checkpoint fingerprint, the training seed and the metric definition. Two files that both load successfully can still encode models trained for different tasks. That is why the architecture comparison below is kept separate from claims about performance.

## Two architectures to read side by side

| Stage | [Early fusion](examples/affect/affect_early_fusion.py) | [Local late-fusion variant](examples/affect/affect_late_fusion_chenyu_local.py) |
|---|---|---|
| Per-stream processing | Identity encoders | Separate recurrent encoders |
| Combination | `ConcatEarly` joins inputs before sequence processing | `Concat` joins encoded representations |
| Prediction | A recurrent model and prediction layers process the joint sequence | An MLP consumes the combined representation |

The local variant uses hidden widths of 512, 128 and 512. Their sum, **1,152**, explains the input width of its prediction head. Changing an encoder width without updating the head would break this interface.

The [upstream-style late-fusion example](examples/affect/affect_late_fusion.py) provides another point of comparison. MultiBench supplies the training framework, datasets code and fusion building blocks. The course work is represented here by the local configuration and experiment artifacts.

## Before comparing scores

The local variant points at a machine-specific MOSEI file and disables the robustness test in that loader call. The eight saved files at the repository root have `mosi_` names. A matching topic or filename alone cannot establish which dataset or preprocessing produced a checkpoint.

To make an experiment comparable, record the dataset release, feature dimensions, temporal alignment, split identifiers and evaluation metric. Train the alternatives under matched conditions and report variation over seeds. Report robustness separately from clean evaluation. Early fusion also needs a defensible alignment between streams.

## Inspect the archive without training

```sh
python3 inspect_checkpoints.py
python3 -m py_compile examples/affect/affect_early_fusion.py examples/affect/affect_late_fusion.py
```

The [inventory](inspect_checkpoints.py) fingerprints all eight files with SHA-256 without loading model objects. The example scripts parsed locally. The [environment definition](environment.yml) is a starting point for a full reproduction, which would also require licensed data, corrected local paths and compatible compute. No model ranking follows from these checks.

[Team and upstream credits (archive)](https://github.com/thechenyuzhang/MultiBench/blob/030be75d238b4b3e5b0af965031f0ec220f35b89/README.md)
