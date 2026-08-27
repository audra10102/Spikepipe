## kilosort 4 settings



!!important!! - https://kilosort.readthedocs.io/en/latest/parameters.html
--> defaults are bad for non-neuropixels probes

in `settings` dictionary supplied to run_kilosort(settings=)

* `nblocks`: num of sections probe is divided (lengthwise) into for registration / correction
    * 1: rigid registration (same drift assumed for whole probe)
    * 5: suggested for single shank npx (according to manual)
    * 0: turn off drift correction
      *   suggested for 64ch or sparse, probes (not enough sites to accurately estimate drift)
    * how are double sided probes going to affect drift estimation if their geometry is not specified properly??
* `dmin`: vertical spacing for initial seed templates for spike detection
* `dminx`: horizontal spacing
    * imagine kilosort seeds an initial grid of putative neuron locations / sources
      * each source seed produces some waveform on all channels (varies by distance)
      * `dmin` and `dminx` control the resolution of this grid
        * too fine grid = more (unnecessary) compute, resolution beyond what your sampling can solve, numerical instability
        * too coarse: lose info
        * rule of thumb to set grid to be roughly equal to recording site spacing
    * by default, kilosort calculates the median (vertical?) distance between contacts and uses that as `dmin`
    * whereas `dminx` is set to 32 by default (recommended for neuropixels)
      * why not also perform some default calculation of site spacing?
        * because across different probes, vertical site spacing is usually way more stereotyped than horizontal
        * sites are spaced evenly lengthwise
      * for non-neuropixels, i guess if your lateral spacing is also fairly uniform, use some median
* `nearest_templates`: should set to match number of channels on probe (shank)
* CAR: `do_CAR` (?) consider, or try, not using or using local CAR. Unsure. Is CAR across all kcoords? or within kcoords


----------
other settings:

* `templates_from_data` (default=True)
    * builds spike detection templates from data instead of using pre-loaded universals
      * intuitively, expect to work well if data is clean, and not so well if data is noisy
    * Ivana O. says it makes a difference to her outcomes


  
### settings to be tweaked for short probes or non-neuropixels probes

https://github.com/MouseLand/Kilosort/issues/949
https://github.com/MouseLand/Kilosort/issues/792
https://github.com/MouseLand/Kilosort/issues/686





