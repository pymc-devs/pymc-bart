<a id="0.14.0"></a>
# [0.14.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.14.0) - 2026-12-22

## What's Changed
* Add optional rug to plot_pdp by [@kushagra240](https://github.com/kushagra240) in [#291](https://github.com/pymc-devs/pymc-bart/pull/291)
* Restore example bibliography resolution by [@leninworld](https://github.com/leninworld) in [#293](https://github.com/pymc-devs/pymc-bart/pull/293)
* Validate X and Y input shapes in BART (fixes [#177](https://github.com/pymc-devs/pymc-bart/issues/177)) by [@kushagra240](https://github.com/kushagra240) in [#295](https://github.com/pymc-devs/pymc-bart/pull/295)
* Add `pymc_bart.dims.BART` for `pymc.dims` models by [@juanitorduz](https://github.com/juanitorduz) in [#301](https://github.com/pymc-devs/pymc-bart/pull/301)
* Draw discrete ICE instances as dashed lines by [@leninworld](https://github.com/leninworld) in [#298](https://github.com/pymc-devs/pymc-bart/pull/298)
* Validate split_prior and split_rules length in BART by [@leninworld](https://github.com/leninworld) in [#300](https://github.com/pymc-devs/pymc-bart/pull/300)
* Fix posterior predictive sampling for one-row X and multi-output BART by [@RaphaelFakhri](https://github.com/RaphaelFakhri) in [#297](https://github.com/pymc-devs/pymc-bart/pull/297)


## New Contributors
* [@kushagra240](https://github.com/kushagra240) made their first contribution in [#291](https://github.com/pymc-devs/pymc-bart/pull/291)
* [@leninworld](https://github.com/leninworld) made their first contribution in [#293](https://github.com/pymc-devs/pymc-bart/pull/293)
* [@RaphaelFakhri](https://github.com/RaphaelFakhri) made their first contribution in [#297](https://github.com/pymc-devs/pymc-bart/pull/297)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.13.1...0.14.0

[Changes][0.14.0]


<a id="0.13.1"></a>
# [0.13.1](https://github.com/pymc-devs/pymc-bart/releases/tag/0.13.1) - 2026-08-16

## What's Changed
* install bartrs from pypi by [@OttoVintola](https://github.com/OttoVintola) in [#287](https://github.com/pymc-devs/pymc-bart/pull/287)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.13.0...0.13.1

[Changes][0.13.1]


<a id="0.13.0"></a>
# [0.13.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.13.0) - 2026-08-14

## What's Changed
* [pre-commit.ci] pre-commit autoupdate by [@pre-commit-ci](https://github.com/pre-commit-ci)[bot] in [#271](https://github.com/pymc-devs/pymc-bart/pull/271)
* [pre-commit.ci] pre-commit autoupdate by [@pre-commit-ci](https://github.com/pre-commit-ci)[bot] in [#274](https://github.com/pymc-devs/pymc-bart/pull/274)
* [pre-commit.ci] pre-commit autoupdate by [@pre-commit-ci](https://github.com/pre-commit-ci)[bot] in [#275](https://github.com/pymc-devs/pymc-bart/pull/275)
* Fix streched figures by [@aloctavodia](https://github.com/aloctavodia) in [#277](https://github.com/pymc-devs/pymc-bart/pull/277)
* Rust sampler by [@OttoVintola](https://github.com/OttoVintola) in [#276](https://github.com/pymc-devs/pymc-bart/pull/276)
* Add regression test for models with mutable named dimension by [@OttoVintola](https://github.com/OttoVintola) in [#282](https://github.com/pymc-devs/pymc-bart/pull/282)
* Better tree storage by [@OttoVintola](https://github.com/OttoVintola) in [#283](https://github.com/pymc-devs/pymc-bart/pull/283)
* update pymc version by [@OttoVintola](https://github.com/OttoVintola) in [#286](https://github.com/pymc-devs/pymc-bart/pull/286)

## New Contributors
* [@OttoVintola](https://github.com/OttoVintola) made their first contribution in [#276](https://github.com/pymc-devs/pymc-bart/pull/276)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.12.0...0.13.0

[Changes][0.13.0]


<a id="0.12.0"></a>
# [0.12.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.12.0) - 2026-05-13

## What's Changed
* Fix python_requires so that wheels match declared Python requirements by [@maresb](https://github.com/maresb) in [#248](https://github.com/pymc-devs/pymc-bart/pull/248)
* Run whole suite with C and Numba linkers by [@aloctavodia](https://github.com/aloctavodia) in [#257](https://github.com/pymc-devs/pymc-bart/pull/257)
* Adapt sample to use new progress bar by [@fonnesbeck](https://github.com/fonnesbeck) in [#259](https://github.com/pymc-devs/pymc-bart/pull/259)
* Use var index in plot_pdp and plot_ice by [@aloctavodia](https://github.com/aloctavodia) in [#261](https://github.com/pymc-devs/pymc-bart/pull/261)
* Use PyMC v6, Pytensor v3 and ArviZ 1.1 by [@aloctavodia](https://github.com/aloctavodia) in [#269](https://github.com/pymc-devs/pymc-bart/pull/269)

## New Contributors
* [@fonnesbeck](https://github.com/fonnesbeck) made their first contribution in [#259](https://github.com/pymc-devs/pymc-bart/pull/259)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.11.0...0.12.0

[Changes][0.12.0]


<a id="0.11.0"></a>
# [0.11.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.11.0) - 2025-10-21

## What's Changed
* add function to export the vi results to kulprit by [@aloctavodia](https://github.com/aloctavodia) in [#237](https://github.com/pymc-devs/pymc-bart/pull/237)
* use base64 encoding for variable importance by [@aloctavodia](https://github.com/aloctavodia) in [#247](https://github.com/pymc-devs/pymc-bart/pull/247)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.10.0...0.11.0

[Changes][0.11.0]


<a id="0.10.0"></a>
# [0.10.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.10.0) - 2025-07-18

## What's Changed
* Use ArviZ-stats by [@aloctavodia](https://github.com/aloctavodia) in [#232](https://github.com/pymc-devs/pymc-bart/pull/232)
* Add support for multiple BART random variables per model. by [@derekpowell](https://github.com/derekpowell) in [#231](https://github.com/pymc-devs/pymc-bart/pull/231)
* encode vi and update to work with multiple RVs by [@aloctavodia](https://github.com/aloctavodia) in [#235](https://github.com/pymc-devs/pymc-bart/pull/235)


## New Contributors
* [@derekpowell](https://github.com/derekpowell) made their first contribution in [#231](https://github.com/pymc-devs/pymc-bart/pull/231)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.9.2...0.10.0

[Changes][0.10.0]


<a id="0.9.2"></a>
# [0.9.2](https://github.com/pymc-devs/pymc-bart/releases/tag/0.9.2) - 2025-06-12

## What's Changed
* Update requirements.txt by [@juanitorduz](https://github.com/juanitorduz) in [#230](https://github.com/pymc-devs/pymc-bart/pull/230)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.9.1...0.9.2

[Changes][0.9.2]


<a id="0.9.1"></a>
# [0.9.1](https://github.com/pymc-devs/pymc-bart/releases/tag/0.9.1) - 2025-05-19

## What's Changed
* misc doc improvements and theme update by [@OriolAbril](https://github.com/OriolAbril) in [#225](https://github.com/pymc-devs/pymc-bart/pull/225)
* Use last pymc version by [@aloctavodia](https://github.com/aloctavodia) in [#227](https://github.com/pymc-devs/pymc-bart/pull/227)

## New Contributors
* [@OriolAbril](https://github.com/OriolAbril) made their first contribution in [#225](https://github.com/pymc-devs/pymc-bart/pull/225)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.9.0...0.9.1

[Changes][0.9.1]


<a id="0.9.0"></a>
# [0.9.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.9.0) - 2025-03-10

## What's Changed
* Update MyPy 14 by [@juanitorduz](https://github.com/juanitorduz) in [#210](https://github.com/pymc-devs/pymc-bart/pull/210)
* Automatic Changelog by [@aloctavodia](https://github.com/aloctavodia) in [#213](https://github.com/pymc-devs/pymc-bart/pull/213)
* Adds get_variable_inclusion function by [@aloctavodia](https://github.com/aloctavodia) in [#214](https://github.com/pymc-devs/pymc-bart/pull/214)
* Refactor rng_fn method by [@aloctavodia](https://github.com/aloctavodia) in [#212](https://github.com/pymc-devs/pymc-bart/pull/212)
* Fix docs by adding path of config by [@juanitorduz](https://github.com/juanitorduz) in [#217](https://github.com/pymc-devs/pymc-bart/pull/217)
* Enhance `plot_pdp` and fix `plot_scatter_submodels` by [@AlexAndorra](https://github.com/AlexAndorra) in [#218](https://github.com/pymc-devs/pymc-bart/pull/218)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.8.2...0.9.0

[Changes][0.9.0]


<a id="0.8.2"></a>
# [0.8.2](https://github.com/pymc-devs/pymc-bart/releases/tag/0.8.2) - 2024-12-23

## What's Changed
* Compute_variable_importance: fix bug with non-default shapes by [@aloctavodia](https://github.com/aloctavodia) in [#208](https://github.com/pymc-devs/pymc-bart/pull/208)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.8.1...0.8.2

[Changes][0.8.2]


<a id="0.8.1"></a>
# [0.8.1](https://github.com/pymc-devs/pymc-bart/releases/tag/0.8.1) - 2024-12-20

## What's Changed
* Patch for case when Y is a TensorVariable by [@AlexAndorra](https://github.com/AlexAndorra) in [#206](https://github.com/pymc-devs/pymc-bart/pull/206)
* Fix bug with labels in variable importance, add reference line, remove deprecation warning by [@aloctavodia](https://github.com/aloctavodia) in [#207](https://github.com/pymc-devs/pymc-bart/pull/207)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.8.0...0.8.1

[Changes][0.8.1]


<a id="0.8.0"></a>
# [0.8.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.8.0) - 2024-12-17

## What's Changed

* Add new vi plots by [@aloctavodia](https://github.com/aloctavodia) in [#196](https://github.com/pymc-devs/pymc-bart/pull/196)
* Allows plotting a subset of the variables once the variable's importance has been computed  by [@aloctavodia](https://github.com/aloctavodia) in [#200](https://github.com/pymc-devs/pymc-bart/pull/200)
* Enable passing `Y` as a `SharedVariable` to `pm.Bart` by [@AlexAndorra](https://github.com/AlexAndorra) in [#202](https://github.com/pymc-devs/pymc-bart/pull/202)
* Improve docs, aesthetics and functionality by [@aloctavodia](https://github.com/aloctavodia) in [#198](https://github.com/pymc-devs/pymc-bart/pull/198)


## New Contributors
* [@AlexAndorra](https://github.com/AlexAndorra) made their first contribution in [#202](https://github.com/pymc-devs/pymc-bart/pull/202)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.7.1...0.8.0

[Changes][0.8.0]


<a id="0.7.1"></a>
# [0.7.1](https://github.com/pymc-devs/pymc-bart/releases/tag/0.7.1) - 2024-11-07

## What's Changed
* Conform to recent changes in pymc by [@aloctavodia](https://github.com/aloctavodia) in [#194](https://github.com/pymc-devs/pymc-bart/pull/194)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.7.0...0.7.1

[Changes][0.7.1]


<a id="0.7.0"></a>
# [0.7.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.7.0) - 2024-09-05

## What's Changed
* Allow Y to be a tensor by [@aloctavodia](https://github.com/aloctavodia) in [#180](https://github.com/pymc-devs/pymc-bart/pull/180)
* improve plot_variable_importance by [@aloctavodia](https://github.com/aloctavodia) in [#182](https://github.com/pymc-devs/pymc-bart/pull/182)
* move x_angle to plot_kwargs by [@aloctavodia](https://github.com/aloctavodia) in [#185](https://github.com/pymc-devs/pymc-bart/pull/185)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.6.0...0.7.0

[Changes][0.7.0]


<a id="0.6.0"></a>
# [0.6.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.6.0) - 2024-08-16

## What's Changed
* Add categorical example by [@PabloGGaray](https://github.com/PabloGGaray) in [#167](https://github.com/pymc-devs/pymc-bart/pull/167)
* Fix np.float_ type by [@juanitorduz](https://github.com/juanitorduz) in [#171](https://github.com/pymc-devs/pymc-bart/pull/171)
* Support Polars by [@aloctavodia](https://github.com/aloctavodia) in [#179](https://github.com/pymc-devs/pymc-bart/pull/179)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.14...0.6.0

[Changes][0.6.0]


<a id="0.5.14"></a>
# [0.5.14](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.14) - 2024-05-14

## What's Changed
* Less than equal PyMC Version by [@juanitorduz](https://github.com/juanitorduz) in [#164](https://github.com/pymc-devs/pymc-bart/pull/164)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.13...0.5.14

[Changes][0.5.14]


<a id="0.5.13"></a>
# [0.5.13](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.13) - 2024-05-13

## What's Changed
* Update pymc version requirements.txt by [@juanitorduz](https://github.com/juanitorduz) in [#163](https://github.com/pymc-devs/pymc-bart/pull/163)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.12...0.5.13

[Changes][0.5.13]


<a id="0.5.12"></a>
# [0.5.12](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.12) - 2024-04-18

## What's Changed
* Unpin numpy by [@maresb](https://github.com/maresb) in [#156](https://github.com/pymc-devs/pymc-bart/pull/156)
* Resolve deprecation warning for `pytensor`'s `Variable` by [@RyanAugust](https://github.com/RyanAugust) in [#159](https://github.com/pymc-devs/pymc-bart/pull/159)

## New Contributors
* [@RyanAugust](https://github.com/RyanAugust) made their first contribution in [#159](https://github.com/pymc-devs/pymc-bart/pull/159)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.11...0.5.12

[Changes][0.5.12]


<a id="0.5.11"></a>
# [0.5.11](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.11) - 2024-03-15

## What's Changed
* Add citation file by [@PabloGGaray](https://github.com/PabloGGaray) in [#151](https://github.com/pymc-devs/pymc-bart/pull/151)
* Rename moment to support_point by [@PabloGGaray](https://github.com/PabloGGaray) in [#154](https://github.com/pymc-devs/pymc-bart/pull/154)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.10...0.5.11

[Changes][0.5.11]


<a id="0.5.10"></a>
# [0.5.10](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.10) - 2024-03-14

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.8...0.5.10

[Changes][0.5.10]


<a id="0.5.9"></a>
# [0.5.9](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.9) - 2024-03-14

## What's Changed
* Ruff linter + pre-commit integration by [@juanitorduz](https://github.com/juanitorduz) in [#140](https://github.com/pymc-devs/pymc-bart/pull/140)
* Improve CONTRIBUTING guidelines by [@juanitorduz](https://github.com/juanitorduz) in [#141](https://github.com/pymc-devs/pymc-bart/pull/141)
* Add Usage and Table of Contents, to the README file, enhance Installation section, and fix top header by [@NicholasLindner](https://github.com/NicholasLindner) in [#143](https://github.com/pymc-devs/pymc-bart/pull/143)

## New Contributors
* [@NicholasLindner](https://github.com/NicholasLindner) made their first contribution in [#143](https://github.com/pymc-devs/pymc-bart/pull/143)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.7...0.5.9

[Changes][0.5.9]


<a id="0.5.8"></a>
# [0.5.8](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.8) - 2024-03-14

## What's Changed
* Ruff linter + pre-commit integration by [@juanitorduz](https://github.com/juanitorduz) in [#140](https://github.com/pymc-devs/pymc-bart/pull/140)
* Improve CONTRIBUTING guidelines by [@juanitorduz](https://github.com/juanitorduz) in [#141](https://github.com/pymc-devs/pymc-bart/pull/141)
* Add Usage and Table of Contents, to the README file, enhance Installation section, and fix top header by [@NicholasLindner](https://github.com/NicholasLindner) in [#143](https://github.com/pymc-devs/pymc-bart/pull/143)


## New Contributors
* [@NicholasLindner](https://github.com/NicholasLindner) made their first contribution in [#143](https://github.com/pymc-devs/pymc-bart/pull/143)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.7...0.5.8

[Changes][0.5.8]


<a id="0.5.7"></a>
# [0.5.7](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.7) - 2023-12-29

## What's Changed
* Properly handle nans when jittering by [@aloctavodia](https://github.com/aloctavodia) in [#136](https://github.com/pymc-devs/pymc-bart/pull/136)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.6...0.5.7

[Changes][0.5.7]


<a id="0.5.6"></a>
# [0.5.6](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.6) - 2023-12-23

## What's Changed
* Fix bug in plot_ice, and clean docstring of plot_ice and plot_pdp by [@aloctavodia](https://github.com/aloctavodia) in [#135](https://github.com/pymc-devs/pymc-bart/pull/135)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.5...0.5.6

[Changes][0.5.6]


<a id="0.5.5"></a>
# [0.5.5](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.5) - 2023-12-22

## What's Changed
* add jitter to duplicated values for continuous splitting rule by [@aloctavodia](https://github.com/aloctavodia) in [#129](https://github.com/pymc-devs/pymc-bart/pull/129)
* link GitHub icon to pymc-bart repo by [@aloctavodia](https://github.com/aloctavodia) in [#131](https://github.com/pymc-devs/pymc-bart/pull/131)
* VI remove unnecessary evaluations for the backward method by [@aloctavodia](https://github.com/aloctavodia) in [#132](https://github.com/pymc-devs/pymc-bart/pull/132)
* jitter only arrays of whole numbers by [@aloctavodia](https://github.com/aloctavodia) in [#133](https://github.com/pymc-devs/pymc-bart/pull/133)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.3...0.5.5

[Changes][0.5.5]


<a id="0.5.4"></a>
# [0.5.4](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.4) - 2023-11-21

## What's Changed
* add jitter to duplicated values for continuous splitting rule by [@aloctavodia](https://github.com/aloctavodia) in [#129](https://github.com/pymc-devs/pymc-bart/pull/129)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.3...0.5.4

[Changes][0.5.4]


<a id="0.5.3"></a>
# [0.5.3](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.3) - 2023-11-18

## What's Changed
* improve variable importance computation by adding backward method by [@aloctavodia](https://github.com/aloctavodia) in [#125](https://github.com/pymc-devs/pymc-bart/pull/125)
* set new paths to notebooks by [@aloctavodia](https://github.com/aloctavodia) in [#126](https://github.com/pymc-devs/pymc-bart/pull/126)
* fix case examples by [@aloctavodia](https://github.com/aloctavodia) in [#127](https://github.com/pymc-devs/pymc-bart/pull/127)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.2...0.5.3

[Changes][0.5.3]


<a id="0.5.2"></a>
# [0.5.2](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.2) - 2023-10-27

## What's Changed
* Minor doctrings and types improvements by [@juanitorduz](https://github.com/juanitorduz) in [#108](https://github.com/pymc-devs/pymc-bart/pull/108)
* Fix ICE plot when there is a discrete variable by [@juanitorduz](https://github.com/juanitorduz) in [#107](https://github.com/pymc-devs/pymc-bart/pull/107)
* Add support python 3.11 by [@juanitorduz](https://github.com/juanitorduz) in [#109](https://github.com/pymc-devs/pymc-bart/pull/109)
* Add issue templates by [@PabloGGaray](https://github.com/PabloGGaray) in [#113](https://github.com/pymc-devs/pymc-bart/pull/113)
* Add conda option by [@PabloGGaray](https://github.com/PabloGGaray) in [#114](https://github.com/pymc-devs/pymc-bart/pull/114)
* fix split_prior bug by [@aloctavodia](https://github.com/aloctavodia) in [#115](https://github.com/pymc-devs/pymc-bart/pull/115)
* Add logo by [@aloctavodia](https://github.com/aloctavodia) in [#116](https://github.com/pymc-devs/pymc-bart/pull/116)
* clean logo by [@aloctavodia](https://github.com/aloctavodia) in [#117](https://github.com/pymc-devs/pymc-bart/pull/117)
* Add plot_ice to API description on the webpage by [@PabloGGaray](https://github.com/PabloGGaray) in [#119](https://github.com/pymc-devs/pymc-bart/pull/119)
* Better handling of discrete variables  and other minor fixes by [@aloctavodia](https://github.com/aloctavodia) in [#121](https://github.com/pymc-devs/pymc-bart/pull/121)



**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.0...0.5.2

[Changes][0.5.2]


<a id="O.5.1"></a>
# [O.5.1](https://github.com/pymc-devs/pymc-bart/releases/tag/O.5.1) - 2023-07-12

## What's Changed
* Minor doctrings and types improvements by [@juanitorduz](https://github.com/juanitorduz) in [#108](https://github.com/pymc-devs/pymc-bart/pull/108)
* Fix ICE plot when there is a discrete variable by [@juanitorduz](https://github.com/juanitorduz) in [#107](https://github.com/pymc-devs/pymc-bart/pull/107)
* Add support python 3.11 by [@juanitorduz](https://github.com/juanitorduz) in [#109](https://github.com/pymc-devs/pymc-bart/pull/109)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.5.0...O.5.1

[Changes][O.5.1]


<a id="0.5.0"></a>
# [0.5.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.5.0) - 2023-07-10

## What's Changed
* Add pre-commit hooks by [@juanitorduz](https://github.com/juanitorduz) in [#75](https://github.com/pymc-devs/pymc-bart/pull/75)
* Add mypy init by [@juanitorduz](https://github.com/juanitorduz) in [#78](https://github.com/pymc-devs/pymc-bart/pull/78)
* Do not store index at each node. by [@howsiyu](https://github.com/howsiyu) in [#80](https://github.com/pymc-devs/pymc-bart/pull/80)
* Add linear response [@juanitorduz](https://github.com/juanitorduz) in [#79](https://github.com/pymc-devs/pymc-bart/pull/79)
* Do weighted mean when pruning by [@aloctavodia](https://github.com/aloctavodia) in [#83](https://github.com/pymc-devs/pymc-bart/pull/83)
* Implement fast version of pdp by [@aloctavodia](https://github.com/aloctavodia) in [#85](https://github.com/pymc-devs/pymc-bart/pull/85)
* Add error bars to variable importance by [@aloctavodia](https://github.com/aloctavodia) in [#90](https://github.com/pymc-devs/pymc-bart/pull/90)
* Compute running variance for leaf nodes by [@aloctavodia](https://github.com/aloctavodia) in [#91](https://github.com/pymc-devs/pymc-bart/pull/91)
* Improve doc style and add missing examples by [@aloctavodia](https://github.com/aloctavodia) in [#92](https://github.com/pymc-devs/pymc-bart/pull/92)
* Make the Repo more welcoming with a clear title by [@juanitorduz](https://github.com/juanitorduz) in [#94](https://github.com/pymc-devs/pymc-bart/pull/94)
* Improve docstrings new alpha and beta parameters by [@juanitorduz](https://github.com/juanitorduz) in [#95](https://github.com/pymc-devs/pymc-bart/pull/95)
* Allow different splitting rules by [@velochy](https://github.com/velochy) in [#96](https://github.com/pymc-devs/pymc-bart/pull/96)
* Allow training separate tree structures if training multiple trees by [@velochy](https://github.com/velochy) in [#98](https://github.com/pymc-devs/pymc-bart/pull/98)

## New Contributors
* [@howsiyu](https://github.com/howsiyu) made their first contribution in [#80](https://github.com/pymc-devs/pymc-bart/pull/80)
* [@velochy](https://github.com/velochy) made their first contribution in [#96](https://github.com/pymc-devs/pymc-bart/pull/96)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.4.0...0.5.0

[Changes][0.5.0]


<a id="0.4.0"></a>
# [0.4.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.4.0) - 2023-03-17

## What's Changed
* fig bug systematic resampling and add func argument by [@aloctavodia](https://github.com/aloctavodia) in [#61](https://github.com/pymc-devs/pymc-bart/pull/61) and  [#66](https://github.com/pymc-devs/pymc-bart/pull/66)
* add tests for individual functions/methods in PGBART by [@aloctavodia](https://github.com/aloctavodia) in [#64](https://github.com/pymc-devs/pymc-bart/pull/64)
* Modify resampling schema and refactor  by [@aloctavodia](https://github.com/aloctavodia) in [#65](https://github.com/pymc-devs/pymc-bart/pull/65)
* add plot_convergence by [@aloctavodia](https://github.com/aloctavodia) in [#67](https://github.com/pymc-devs/pymc-bart/pull/67) and [@aloctavodia](https://github.com/aloctavodia) in [#68](https://github.com/pymc-devs/pymc-bart/pull/68)
* Improve plot_dependence by [@PabloGGaray](https://github.com/PabloGGaray) in [#70](https://github.com/pymc-devs/pymc-bart/pull/70) and  [@aloctavodia](https://github.com/aloctavodia) in [#71](https://github.com/pymc-devs/pymc-bart/pull/71) and in [#73](https://github.com/pymc-devs/pymc-bart/pull/73)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.3.2...0.4.0

[Changes][0.4.0]


<a id="0.3.2"></a>
# [0.3.2](https://github.com/pymc-devs/pymc-bart/releases/tag/0.3.2) - 2023-02-03

## What's Changed
* Refactor and [@njit](https://github.com/njit) on methods by [@fjloyola](https://github.com/fjloyola) in [#54](https://github.com/pymc-devs/pymc-bart/pull/54)
* Fix shape error [@aloctavodia](https://github.com/aloctavodia) in [#57](https://github.com/pymc-devs/pymc-bart/pull/57) and [#59](https://github.com/pymc-devs/pymc-bart/pull/59)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.3.1...0.3.2

[Changes][0.3.2]


<a id="0.3.1"></a>
# [0.3.1](https://github.com/pymc-devs/pymc-bart/releases/tag/0.3.1) - 2023-01-26

## What's Changed
* Fix Url pymc-bart on documentation by [@fjloyola](https://github.com/fjloyola) in [#34](https://github.com/pymc-devs/pymc-bart/pull/34)
* Fixing issue ThemeError for read the docs by [@fjloyola](https://github.com/fjloyola) in [#37](https://github.com/pymc-devs/pymc-bart/pull/37)
* Refactor to avoid inheritance in BaseNode by [@fjloyola](https://github.com/fjloyola) in [#35](https://github.com/pymc-devs/pymc-bart/pull/35)
* Add link to license by [@PabloGGaray](https://github.com/PabloGGaray) in [#39](https://github.com/pymc-devs/pymc-bart/pull/39)
* Improvements over Tree implementation by [@fjloyola](https://github.com/fjloyola) in [#40](https://github.com/pymc-devs/pymc-bart/pull/40)
* fix import error from pymc 5.0.2 by [@juanitorduz](https://github.com/juanitorduz) in [#43](https://github.com/pymc-devs/pymc-bart/pull/43)
* Update pymc minimum version  by [@aloctavodia](https://github.com/aloctavodia) in [#45](https://github.com/pymc-devs/pymc-bart/pull/45)
* Avoid Deepcopy on Tree and ParticleTree by [@fjloyola](https://github.com/fjloyola) in [#47](https://github.com/pymc-devs/pymc-bart/pull/47)

## New Contributors
* [@fjloyola](https://github.com/fjloyola) made their first contribution in [#34](https://github.com/pymc-devs/pymc-bart/pull/34)
* [@juanitorduz](https://github.com/juanitorduz) made their first contribution in [#43](https://github.com/pymc-devs/pymc-bart/pull/43)

**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.3.0...0.3.1

[Changes][0.3.1]


<a id="0.3.0"></a>
# [0.3.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.3.0) - 2022-12-22

## What's Changed
* Update README with conda installation by [@maresb](https://github.com/maresb) in [#26](https://github.com/pymc-devs/pymc-bart/pull/26)
* Fix broken URL by [@maresb](https://github.com/maresb) in [#27](https://github.com/pymc-devs/pymc-bart/pull/27)
* Update to PyMC 5 and PyTensor by [@aloctavodia](https://github.com/aloctavodia) in [#29](https://github.com/pymc-devs/pymc-bart/pull/29)


**Full Changelog**: https://github.com/pymc-devs/pymc-bart/compare/0.2.1...0.3.0

[Changes][0.3.0]


<a id="0.2.1"></a>
# [0.2.1](https://github.com/pymc-devs/pymc-bart/releases/tag/0.2.1) - 2022-11-07



[Changes][0.2.1]


<a id="0.2.0"></a>
# [0.2.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.2.0) - 2022-11-03



[Changes][0.2.0]


<a id="0.1.0"></a>
# [0.1.0](https://github.com/pymc-devs/pymc-bart/releases/tag/0.1.0) - 2022-10-26



[Changes][0.1.0]


<a id="0.0.3"></a>
# [0.0.3](https://github.com/pymc-devs/pymc-bart/releases/tag/0.0.3) - 2022-09-13



[Changes][0.0.3]


[0.14.0]: https://github.com/pymc-devs/pymc-bart/compare/0.13.1...0.14.0
[0.13.1]: https://github.com/pymc-devs/pymc-bart/compare/0.13.0...0.13.1
[0.13.0]: https://github.com/pymc-devs/pymc-bart/compare/0.12.0...0.13.0
[0.12.0]: https://github.com/pymc-devs/pymc-bart/compare/0.11.0...0.12.0
[0.11.0]: https://github.com/pymc-devs/pymc-bart/compare/0.10.0...0.11.0
[0.10.0]: https://github.com/pymc-devs/pymc-bart/compare/0.9.2...0.10.0
[0.9.2]: https://github.com/pymc-devs/pymc-bart/compare/0.9.1...0.9.2
[0.9.1]: https://github.com/pymc-devs/pymc-bart/compare/0.9.0...0.9.1
[0.9.0]: https://github.com/pymc-devs/pymc-bart/compare/0.8.2...0.9.0
[0.8.2]: https://github.com/pymc-devs/pymc-bart/compare/0.8.1...0.8.2
[0.8.1]: https://github.com/pymc-devs/pymc-bart/compare/0.8.0...0.8.1
[0.8.0]: https://github.com/pymc-devs/pymc-bart/compare/0.7.1...0.8.0
[0.7.1]: https://github.com/pymc-devs/pymc-bart/compare/0.7.0...0.7.1
[0.7.0]: https://github.com/pymc-devs/pymc-bart/compare/0.6.0...0.7.0
[0.6.0]: https://github.com/pymc-devs/pymc-bart/compare/0.5.14...0.6.0
[0.5.14]: https://github.com/pymc-devs/pymc-bart/compare/0.5.13...0.5.14
[0.5.13]: https://github.com/pymc-devs/pymc-bart/compare/0.5.12...0.5.13
[0.5.12]: https://github.com/pymc-devs/pymc-bart/compare/0.5.11...0.5.12
[0.5.11]: https://github.com/pymc-devs/pymc-bart/compare/0.5.10...0.5.11
[0.5.10]: https://github.com/pymc-devs/pymc-bart/compare/0.5.9...0.5.10
[0.5.9]: https://github.com/pymc-devs/pymc-bart/compare/0.5.8...0.5.9
[0.5.8]: https://github.com/pymc-devs/pymc-bart/compare/0.5.7...0.5.8
[0.5.7]: https://github.com/pymc-devs/pymc-bart/compare/0.5.6...0.5.7
[0.5.6]: https://github.com/pymc-devs/pymc-bart/compare/0.5.5...0.5.6
[0.5.5]: https://github.com/pymc-devs/pymc-bart/compare/0.5.4...0.5.5
[0.5.4]: https://github.com/pymc-devs/pymc-bart/compare/0.5.3...0.5.4
[0.5.3]: https://github.com/pymc-devs/pymc-bart/compare/0.5.2...0.5.3
[0.5.2]: https://github.com/pymc-devs/pymc-bart/compare/O.5.1...0.5.2
[O.5.1]: https://github.com/pymc-devs/pymc-bart/compare/0.5.0...O.5.1
[0.5.0]: https://github.com/pymc-devs/pymc-bart/compare/0.4.0...0.5.0
[0.4.0]: https://github.com/pymc-devs/pymc-bart/compare/0.3.2...0.4.0
[0.3.2]: https://github.com/pymc-devs/pymc-bart/compare/0.3.1...0.3.2
[0.3.1]: https://github.com/pymc-devs/pymc-bart/compare/0.3.0...0.3.1
[0.3.0]: https://github.com/pymc-devs/pymc-bart/compare/0.2.1...0.3.0
[0.2.1]: https://github.com/pymc-devs/pymc-bart/compare/0.2.0...0.2.1
[0.2.0]: https://github.com/pymc-devs/pymc-bart/compare/0.1.0...0.2.0
[0.1.0]: https://github.com/pymc-devs/pymc-bart/compare/0.0.3...0.1.0
[0.0.3]: https://github.com/pymc-devs/pymc-bart/tree/0.0.3

<!-- Generated by https://github.com/rhysd/changelog-from-release v3.9.1 -->
