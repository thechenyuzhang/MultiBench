# Multimodal sentiment experiments with MultiBench

Michelle Kim, Summer and Chenyu Zhang used this fork of [MultiBench](https://cmu-multicomp-lab.github.io/multibench/) for MAS.S60 How2AI. The local experiments explore where language, audio and visual representations should be combined.

## Follow the analysis

Compare [early fusion](examples/affect/affect_early_fusion.py) with [late fusion](examples/affect/affect_late_fusion.py) and [the local variant](examples/affect/affect_late_fusion_chenyu_local.py). Inspect dataset paths and the [environment definition](environment.yml) before attempting training.

The root contains eight `mosi_*.pt` files. Weights alone do not specify an evaluation split, preprocessing version or robustness protocol. A defensible comparison requires matching all three and reporting multiple seeds.

Run `python3 inspect_checkpoints.py` to print a SHA-256 fingerprint of each of the eight checkpoints before comparing copies.

## Offline check

```sh
python3 -m py_compile examples/affect/affect_early_fusion.py examples/affect/affect_late_fusion.py
```

## Results and limits

The two example scripts parse. No checkpoint was deserialized and no training or accuracy claims were reproduced.

[Team and upstream credits at the original revision](https://github.com/thechenyuzhang/MultiBench/blob/030be75d238b4b3e5b0af965031f0ec220f35b89/README.md)
