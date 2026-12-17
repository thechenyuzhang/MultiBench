# Where should language, audio and vision meet in a sentiment model?

**MAS.S60 How2AI** · Michelle Kim, Summer and Chenyu Zhang · Based on [MultiBench](https://cmu-multicomp-lab.github.io/multibench/)

Imagine someone saying “That went well” in a flat voice. Should a model compare words and tone at each time step, or let a separate encoder interpret each stream first?

I ran MultiBench sentiment experiments on CMU-MOSI in Colab and packaged trained weights for comparison. Two choices shaped how I read the results. **Where do the modalities meet? Which examples count toward the score?** The second choice can change accuracy even when every prediction stays fixed.

## One set of predictions, two scores

The [binary evaluation helper](eval_scripts/performance.py) tests whether a score is strictly positive. By default it excludes examples whose reference sentiment is zero. With `exclude_zero=False`, zero joins the nonpositive class. Here is a synthetic example.

| Reference sentiment | Prediction | Exclude neutral | Include neutral |
|---:|---:|---|---|
| +2 | +1 | Correct | Correct |
| −1 | −2 | Correct | Correct |
| 0 | +1 | Omitted | Incorrect |
| **Accuracy** | | **2/2** | **2/3** |

A change in this score can come entirely from how the experiment handles ambiguity. I would report both denominators and retain the per-clip predictions before comparing fusion methods.

## Two architectures to read side by side

| Stage | [Early fusion](examples/affect/affect_early_fusion.py) | [Local late-fusion variant](examples/affect/affect_late_fusion_chenyu_local.py) |
|---|---|---|
| Per-stream processing | Identity encoders | Separate recurrent encoders |
| Combination | `ConcatEarly` joins inputs before sequence processing | `Concat` joins encoded representations |
| Prediction | A recurrent model and prediction layers process the joint sequence | An MLP consumes the combined representation |

The local variant uses hidden widths of 512, 128 and 512. Their sum, **1,152**, explains the input width of its prediction head. Changing an encoder width without updating the head would break this interface.

The [upstream-style late-fusion example](examples/affect/affect_late_fusion.py) provides another point of comparison. MultiBench supplies the training framework, datasets code and fusion building blocks. The course work is represented here by the local configuration and experiment artifacts.

## A checkpoint name can mislead

The early-fusion loader points to a MOSI file. The local late-fusion example loads **MOSEI**, disables robustness testing and still saves to `mosi_lf_best.pt`. The eight `mosi_` artifacts at the repository root need a run record linking each one to its input features and splits before they can support a performance ranking.

For a controlled comparison, fix the dataset release, alignment, split IDs and neutral-label rule. Record feature widths, seeds and checkpoint fingerprints. Compare predictions on the same clips, then report variation over seeds separately from the effect of including neutral examples.

<details>
<summary>Inventory the eight checkpoints without deserializing them</summary>

```sh
python3 inspect_checkpoints.py
python3 -m py_compile examples/affect/affect_early_fusion.py examples/affect/affect_late_fusion.py
```

The [inventory](inspect_checkpoints.py) fingerprints all eight files with SHA-256 without loading model objects. The example scripts parsed locally. The [environment definition](environment.yml) is a starting point for a full reproduction, which would also require licensed data, corrected local paths and compatible compute. No model ranking follows from these checks.

</details>

[MultiBench documentation](https://multibench.readthedocs.io/en/latest/) · [Upstream examples](https://github.com/pliang279/MultiBench/tree/main/examples) · [License](LICENSE)

[Team and upstream credits (archive)](https://github.com/thechenyuzhang/MultiBench/blob/030be75d238b4b3e5b0af965031f0ec220f35b89/README.md)
