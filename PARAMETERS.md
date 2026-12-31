# Where the parameters come from

`configs/literature.json` is the configuration the paper uses; it replaces the
illustrative values of `configs/default.json`, which the regression tests pin.
Each value is marked as **measured** (taken from a published measurement),
**guidance** (from official or manufacturer guidance), **calibrated** (chosen so
the model reproduces a published behaviour), or **assumed** (no source; covered
by the sensitivity sweep).

| Parameter | `default.json` | `literature.json` | Basis | Source | Sweep range |
|---|---|---|---|---|---|
| `UA` cabinet heat-loss coefficient | 1.8 W/K | 1.2 W/K | measured | Paul et al. 2021: fresh-food k·A of 0.78-1.79 W/K across five appliances (134-319 L); 1.22-1.25 W/K for a 167 L fridge | 0.8-1.8 |
| `T_room` kitchen temperature | 22 °C | 18.5 °C | measured | Biglia et al. 2018: mean ambient 18.5 °C (SD 3.4) around 938 appliances in 766 English homes | 15-32 (32 °C is a standard test ambient) |
| `C_food` thermal contents | 5 kg water | 20 kg water-equivalent | calibrated | Chosen so that with the power off and door shut, food goes from 3 °C to 5 °C in 4.0 h, matching the 4 h guidance (FoodSafety.gov) and below the up-to-6 h measured by Scarcelli & Nelson 2013 in a larger cabinet. Includes food, shelves, liner | 5-40 kg |
| `Q_comp` compressor cooling | 80 W | 50 W | calibrated | Chosen for a 42% run time at 18.5 °C and 74% at 32 °C, so the fridge still copes at the hottest standard test ambient | 35-80 |
| Defrost schedule | 1 × 20 min | 2 × 25 min (02:00, 14:00) | guidance | GE Appliances: timed defrost every 8-15 h, usually about 25 min (up to 45 min); Wise 1983 recorded 2001 defrosts in about 28 months (~2.3 per day) | interval 6-15 h, 15-45 min |
| `Q_heat` defrost heat reaching cabinet | 60 W | 60 W | assumed | Heater ratings are 160-350 W, but most of the heat goes into the evaporator and frost, not the cabinet air. Not measured | 30-120 |
| `setpoint` | 3 °C | 3 °C | guidance | Below the 4 °C/40 °F recommendation. Note that real fridges average 5.3 °C (Biglia et al. 2018) | 2-5 |
| Door openings | 3 × 2 min at 200 W | 3 × 2 min at baseline; the sweep samples 0-40 per day of 0.5 min | assumed | Real use: 32.5 fresh-food openings per day of 7.1 s each (Wise 1983); 1-20 per day by interview (Biglia et al. 2018). Ovca & Jevšnik 2009 found door-opening frequency changed food temperature by < 0.5 °C during a 6 h power cut, so this is a second-order effect | 0-40 per day |
| `Q_door` door heat load while open | 200 W | 200 W | assumed | Not measured. Held fixed in the sweep because daily door energy is this load times the number of openings, and the openings are swept; varied one at a time instead (stage `door`) | 0-800 one at a time |
| `C_air` air, walls, shelves | 10 kJ/K | 10 kJ/K | assumed | Sets compressor cycling speed (about 47 starts per day). Not measured | 5-30 kJ/K |
| `h_af` air-food coupling | 5 W/K | 5 W/K | assumed | Sets how far food lags air. Not measured | 2-15 |

## Checks the model passes

| Check | `default.json` | `literature.json` | Target |
|---|---|---|---|
| Power cut, food 3 → 5 °C | 0.9 h | 4.0 h | ~4 h (guidance), up to 6 h measured |
| Food temperature after 4 h power cut | 12.1 °C | 5.0 °C | ≤ 5 °C |
| Compressor run time at 18.5 °C | 44.6% (22 °C) | 41.5% | partial duty, under 100% at 32 °C |
| Normal day, food hours above 40 °F | 0.63 h | 0.00 h | 0 h for a working fridge |

## What still needs real data

`Q_heat`, `C_air`, `h_af` and `Q_door` have no source. A single logged trace from
a real fridge (air and a probe in a water bottle, through one defrost and one
power-off test) would fix all four. Until then, the sensitivity sweep covers
them.

## References

- Paul, A. et al. (2021). Determining the heat flow through the cabinet walls of household refrigerating appliances. *International Journal of Refrigeration*, 121, 235-242. https://doi.org/10.1016/j.ijrefrig.2020.10.007
- Biglia, A., Gemmell, A. J., Foster, H. J., Evans, J. A. (2018). Temperature and energy performance of domestic cold appliances in households in England. *International Journal of Refrigeration*, 87, 172-184. https://doi.org/10.1016/j.ijrefrig.2017.10.022
- James, S. J., Evans, J., James, C. (2008). A review of the performance of domestic refrigerators. *Journal of Food Engineering*, 87(1), 2-10. https://doi.org/10.1016/j.jfoodeng.2007.03.032
- Wise, R. A. (1983). Field test results on the performance of a refrigerator-freezer in a single-family residence. NBSIR 83-2653, National Bureau of Standards. https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nbsir83-2653.pdf
- Scarcelli, J. M., Nelson, D. C. (2013). Loss of electricity and refrigerated foods: avoiding the danger zone. *Hospitality Review*, 31(2), Article 5. http://digitalcommons.fiu.edu/hospitalityreview/vol31/iss2/5
- Ovca, A., Jevšnik, M. (2009). Temperature and time impact on food safety in domestic refrigerator. *International Journal of Sanitary Engineering Research*, 3(1), 17-25.
- FoodSafety.gov. Avoid foodborne illness during temporary power outages. https://www.foodsafety.gov/blog/avoid-foodborne-illness-during-temporary-power-outages
- GE Appliances. Refrigerator - Automatic defrost system. https://products.geappliances.com/appliance/gea-support-search-content?contentId=16679
