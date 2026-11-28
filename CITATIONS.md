# Research citations

Sources behind the design of the Delos downscaling pipeline, grouped by the part of
the method they inform. AGENTS.md §18 lists the key references; this file is the
longer list.

**How the entries were checked (28 Nov 2026).** Bibliographic fields were checked
against Crossref metadata. Each "Shows" line paraphrases the source's abstract, or
its full text where that was read; the bracket at the end says which. "Used here
for" names the feature or step in this repository that the source informs. Where a
source turned out not to support the use it was originally cited for, the entry
says so. Nothing in this file is a verbatim quotation.

---

## Terrain and elevation correction of temperature

**Fiddes J., Gruber S. (2014).** TopoSCALE v.1.0: downscaling gridded climate data in
complex terrain. *Geoscientific Model Development* 7(1), 387–405.
https://doi.org/10.5194/gmd-7-387-2014

- Shows: interpolating pressure-level fields to the sub-grid elevation, with a
  topographic correction of shortwave radiation, improves on the grid-cell value in
  mountain terrain. [abstract]
- Used here for: the elevation-difference predictors `delta_elev_m` and
  `lapse_correction_c`. The sky-view factor (`svf`) is not part of this paper's
  abstract.

**Fiddes J., Aalstad K., Lehning M. (2022).** TopoCLIM: rapid topography-based
downscaling of regional climate model output in complex terrain v1.1. *Geoscientific
Model Development* 15(4), 1753–1768. https://doi.org/10.5194/gmd-15-1753-2022

- Shows: CORDEX output can be quantile-mapped against TopoSCALE-downscaled
  reanalysis to give point-scale projections in complex terrain. [first part of full
  text]
- Used here for: context for bias-adjusting CORDEX against a downscaled reference
  (§13).

**Filhol S., Fiddes J., Aalstad K. (2023).** TopoPyScale: a Python package for
hillslope climate downscaling. *Journal of Open Source Software* 8(86), 5059.
https://doi.org/10.21105/joss.05059

- Shows: a Python implementation of the TopoSCALE terrain parameters. [metadata only]
- Used here for: the definitions of the DEM terrain features (`svf`,
  `dem_slope_deg`, aspect).

**Dutra E. et al. (2020).** Environmental lapse rate for high-resolution land surface
downscaling: an application to ERA5. *Earth and Space Science* 7(5), e2019EA000984.
https://doi.org/10.1029/2019EA000984

- Shows: over the western United States the observed environmental lapse rate is
  about −4.5 K/km rather than the standard −6.5 K/km. A lapse rate derived from ERA5
  profiles improves on a constant one, but large systematic biases limit the gain.
  [abstract]
- Used here for: support for monthly rather than constant lapse rates
  (`MONTHLY_LAPSE_RATES`). It gives no European range and does not discuss coastal or
  insular climates.

**Blandford T.R. et al. (2008).** Seasonal and synoptic variations in near-surface air
temperature lapse rates in a mountainous basin. *Journal of Applied Meteorology and
Climatology* 47(1), 249–261. https://doi.org/10.1175/2007JAMC1565.1

- Shows: the standard −6.5 °C/km suits daily maximum temperature only, and often
  grossly overestimates minimum and mean temperature lapse rates. Monthly lapse rates
  are a practical improvement. [abstract]
- Used here for: monthly lapse rates in `lapse_correction_c`.

**Höhlein K., Hewson T., Westermann R. (2024).** Topographic visualization of
near-surface temperatures for improved lapse rate estimation. arXiv:2406.11894.
https://arxiv.org/abs/2406.11894

- Shows: fixed lapse rates fail where the model grid does not resolve the terrain,
  and an adaptive estimation scheme is proposed. [abstract]
- Used here for: context for treating the elevation correction as uncertain.

**Praskievicz S. (2018).** Downscaling climate-model output in mountainous terrain using
local topographic lapse rates for hydrologic modeling of climate-change impacts.
*Physical Geography* 39(2), 99–117. https://doi.org/10.1080/02723646.2017.1378555

- Shows: monthly local lapse rates derived from PRISM, compared with a statistically
  downscaled product (LOCA). [metadata and search snippet]
- Used here for: context for monthly lapse rates. The file previously linked a
  ResearchGate page whose identity with this paper could not be confirmed.

---

## Coastal influence, fetch and wind exposure

**Daly C., Helmer E.H., Quiñones M. (2003).** Mapping the climate of Puerto Rico, Vieques
and Culebra. *International Journal of Climatology* 23(11), 1359–1381.
https://doi.org/10.1002/joc.937

- Shows: the PRISM coastal-advection model traces the cost-optimal path of marine air
  inland. PRISM greatly beats a −6.5 °C/km method for January minimum temperature,
  and only slightly for July maximum temperature. [full text]
- Used here for: the rationale for coast-distance and directional-fetch predictors
  (`coast_dist_km`, `fetch_*_km`) on an island.

**Daly C., Taylor G.H., Gibson W.P. (1997).** The PRISM approach to mapping
precipitation and temperature. *Proc. 10th AMS Conference on Applied Climatology*,
Reno, 10–12. https://prism.oregonstate.edu/pubs/link/1997_daly-etal_conf-appl-climat.pdf

- Shows: PRISM weights stations by coastal proximity (shortest distance only),
  topographic facet and vertical layer (inversions and the boundary layer). [full
  text]
- Used here for: the physiographic similarity weighting of donor stations
  (`similarity.py`).

**Drobinski P. et al. (2018).** North-western Mediterranean sea-breeze circulation in a
regional climate system model. *Climate Dynamics* 51(3), 1077–1093.
https://doi.org/10.1007/s00382-017-3595-z

- Shows: a 20 km coupled WRF–NEMO regional model reproduces the intensity, direction
  and inland penetration of the sea breeze. [search snippet and metadata]
- Used here for: context only. CERRA resolves the regional circulation, and the
  island's fetch features add the local exposure.

**Mason L.A., Riseng C.M., Layman A.J., Jensen R. (2018).** Effective fetch and relative
exposure index maps for the Laurentian Great Lakes. *Scientific Data* 5, 180295.
https://doi.org/10.1038/sdata.2018.295

- Shows: fetch computed in 36 directions, each the mean of 9 radials, then weighted
  by wind-direction frequency into an exposure index. [full page]
- Used here for: the directional open-water distances `fetch_*_km` (8 directions,
  log1p, capped at 400 km).

**Raymond C., Mankin J.S. (2019).** Assessing present and future coastal moderation of
extreme heat in the eastern United States. *Environmental Research Letters* 14(11),
114002. https://doi.org/10.1088/1748-9326/ab495d

- Shows: on extreme-heat days coasts are about 2–4 °C cooler than sites 60 km inland,
  and climate models underestimate this coastal cooling by 50–75 %. [abstract]
- Used here for: the rationale for coast-distance predictors. The paper does not
  discuss fetch or directional shelter.

**Winstral A., Jonas T., Helbig N. (2017).** Statistical downscaling of gridded wind
speed data using local topography. *Journal of Hydrometeorology* 18(2), 335–348.
https://doi.org/10.1175/JHM-D-16-0054.1

- Shows: wind-exposure metrics from a 25 m DEM separate high-, moderate- and low-wind
  sites. Adjusting forecast distributions with them reduces bias across elevations
  and exposures. [abstract]
- Used here for: `wind_terrain_align` and the exposure features in the wind and gust
  sets.

---

## Topographic position and cold-air pooling

**Pastore M.A. et al. (2024).** Frequent and strong cold-air pooling drives temperate
forest composition. *Ecology and Evolution* 14(4), e11126.
https://doi.org/10.1002/ece3.11126

- Shows: cold-air pooling occurred in 19–43 % of seasons across 48 New England plots,
  sometimes most often in daytime, and reversed the elevational order of conifers.
  [full text]
- Used here for: context for `tpi_500m` and `tpi_2000m`. The paper does not use TPI.

**John A., Olden J.D., Oldfather M.F., Kling M.M., Ackerly D.D. (2024).** Topography
influences diurnal and seasonal microclimate fluctuations in hilly terrain environments of
coastal California. *PLoS ONE* 19(3), e0300378. https://doi.org/10.1371/journal.pone.0300378

- Shows: elevation is the main driver of near-surface temperature, followed by
  hillslope position, canopy and northness. Valley bottoms vary most, and large-scale
  cold-air pooling reverses the elevation effect on mean temperature. [abstract]
- Used here for: the topographic-position features and northness.

---

## Machine learning with terrain predictors

**Chajaei F., Bagheri H. (2024).** Machine learning framework for high-resolution air
temperature downscaling using LiDAR-derived urban morphological features. *Urban
Climate* 57, 102102. https://doi.org/10.1016/j.uclim.2024.102102

- Shows: LightGBM downscales air temperature with RMSE 0.352 K. Its predictors are
  LiDAR urban morphology plus weather variables, not terrain indices. [abstract]
- Used here for: support for LightGBM as the regression model.

**Luo H. et al. (2026).** GeoAI in temperature correction for rice heat stress
monitoring with geostationary meteorological satellites. *ISPRS International Journal
of Geo-Information* 15(1), 31. https://doi.org/10.3390/ijgi15010031

- Shows: in XGBoost, LightGBM and random-forest corrections of gridded temperature,
  the raw temperature dominates feature importance (36.5 %). DEM (11.7 %), TPI
  (9.1 %), slope (8.2 %) and TRI (7.7 %) follow. The ranking is built-in importance,
  not SHAP. [full text]
- Used here for: support for adding terrain predictors to a gridded-temperature
  predictor.

**He H., Wang J., Ding J., Wang L. (2024).** Spatial downscaling of precipitation data in
arid regions based on the XGBoost-MGWR model: a case study of the Turpan–Hami region.
*Land* 13(4), 448. https://doi.org/10.3390/land13040448

- Shows: XGBoost with SHAP selects climate predictors, and a multiscale
  geographically weighted regression adds slope, aspect and elevation. The paper does
  not use TPI. [full text]
- Used here for: context for precipitation downscaling with terrain covariates.

**Fuentes-Franco R. et al. (2025).** Pan-European high-resolution downscaling using deep
learning. *JGR: Machine Learning and Computation* 2(4), e2025JH000630.
https://doi.org/10.1029/2025JH000630

- Shows: a convolutional network emulates 2 m temperature and precipitation and is
  compared with CERRA and HCLIM. It stays close to CERRA but underestimates cold and
  wet extremes. [abstract]
- Used here for: context for the CERRA-patch CNN candidate (AGENTS §16).

**Ericson W. et al. (2025).** Evaluating machine-learning models for wind-speed
downscaling from ECMWF-IFS data. *Quarterly Journal of the Royal Meteorological Society*
151(773), e5063. https://doi.org/10.1002/qj.5063

- Shows: a benchmark of super-resolution networks for wind downscaling. The proposed
  transformer (Windflow-SRnet) has 35 % lower error than linear interpolation.
  [abstract]
- Used here for: context only. The abstract mentions neither LightGBM nor u/v
  predictors; `cerra_u10`/`cerra_v10` stand on the circulation argument in AGENTS §5.

**Kartal S., Basu S., Watson S.J. (2023).** A decision-tree-based measure–correlate–predict
approach for peak wind gust estimation from a global reanalysis dataset. *Wind
Energy Science* 8(10), 1533–1551. https://doi.org/10.5194/wes-8-1533-2023

- Shows: tree-based models estimate peak gusts from reanalysis predictors, with
  feature importances reported. [abstract]
- Used here for: the tree-model gust approach. The rationale for `gust_factor_cerra`
  (gust/wind as a boundary-layer signal) is this project's, not the paper's.

---

## CERRA

**Ridal M. et al. (2024).** CERRA, the Copernicus European Regional Reanalysis system.
*Quarterly Journal of the Royal Meteorological Society* 150(763), 3385–3411.
https://doi.org/10.1002/qj.4764

- Shows: the system description: a 5.5 km grid, an 11 km 10-member ensemble of data
  assimilations, and added value over ERA5 in complex terrain. [abstract]
- Used here for: the grid, orography and forecast-stream handling in
  `cerra_extract.py`.

**Galanaki E. et al. (2023).** Validating the Copernicus European Regional Reanalysis
(CERRA) dataset for human-biometeorological applications. *Environmental Sciences
Proceedings* 26(1), 111. https://doi.org/10.3390/environsciproc2023026111

- Shows: against 35 stations of the NOA network in Greece (2010–2020), CERRA 2 m
  temperature has RMSE mostly below 2 °C with a mainly cold bias. [full text]
- Used here for: evidence that raw CERRA is biased at Greek stations, which the
  station-trained model corrects (§12). The paper reports no elevation dependence.

**Wood R.R. et al. (2025).** Comparison of high-resolution climate reanalysis datasets
for hydro-climatic impact studies. *Hydrology and Earth System Sciences* 29(17), 4153–4178.
https://doi.org/10.5194/hess-29-4153-2025

- Shows: among high-resolution reanalyses, CERRA is the most reliable overall, chiefly
  for precipitation. For temperature the datasets are similar; CERRA and CHELSA have
  smaller biases that clearly increase with elevation. [abstract]
- Used here for: the elevation-difference correction (`delta_elev_m`).

---

## Longwave radiation and sky-view factor

**Yan G., Jiao Z., Wang T., Mu X. (2020).** Modeling surface longwave radiation over
high-relief terrain. *Remote Sensing of Environment* 237, 111556.
https://doi.org/10.1016/j.rse.2019.111556

- Shows: a terrain longwave model (TLRM). Ignoring terrain errs by up to −60 W m⁻² in
  valleys. [search snippets]
- Used here for: the sky-view factor `svf`. The paper says nothing about minimum
  temperature.

A further ResearchGate item (publication 284095517, probably Yan G. et al. 2016,
*Remote Sensing of Environment* 172, 15–27) could not be confirmed and is not relied on.

---

## Quantile mapping and bias adjustment

**Gudmundsson L., Bremnes J.B., Haugen J.E., Engen-Skaugen T. (2012).** Technical note:
downscaling RCM precipitation to the station scale using statistical
transformations – a comparison of methods. *Hydrology and Earth System Sciences*
16(9), 3383–3390. https://doi.org/10.5194/hess-16-3383-2012

- Shows: across 82 Norwegian stations, nonparametric transformations (empirical
  quantile mapping) perform best. [abstract]
- Used here for: the EQM in `bias_correct.py` and the wet-day handling of the
  precipitation blend (§7). The wet-day correction follows the `qmap` R package of
  the same authors.

**Themeßl M.J., Gobiet A., Leuprecht A. (2011).** Empirical-statistical downscaling and
error correction of daily precipitation from regional climate models.
*International Journal of Climatology* 31(10), 1530–1544.
https://doi.org/10.1002/joc.2168

- Shows: quantile mapping is the best of the compared methods, especially at high
  quantiles. [abstract]
- Used here for: quantile mapping of precipitation. The ±45-day day-of-year windows
  are this project's choice.

**Cannon A.J., Sobie S.R., Murdock T.Q. (2015).** Bias correction of GCM precipitation by
quantile mapping: how well do methods preserve changes in quantiles and extremes?
*Journal of Climate* 28(17), 6938–6959. https://doi.org/10.1175/JCLI-D-14-00754.1

- Shows: plain quantile mapping can inflate trends in extremes. Quantile delta mapping
  preserves the model's relative changes. [abstract]
- Used here for: the planned QDM comparison (AGENTS §16, Step 4).

**Lange S. (2019).** Trend-preserving bias adjustment and statistical downscaling with
ISIMIP3BASD (v1.0). *Geoscientific Model Development* 12(7), 3055–3070.
https://doi.org/10.5194/gmd-12-3055-2019

- Used here for: the planned ISIMIP3BASD comparison (Step 4). [metadata]

---

## Precipitation and extremes as learning targets

**Hunt K.M.R. (2025).** Stop using root-mean-square error as a precipitation target!
arXiv:2509.08369. https://arxiv.org/abs/2509.08369

- Shows: RMSE implies Gaussian errors, which precipitation lacks, and a Tweedie-
  deviance loss is proposed instead. [abstract]
- Used here for: the non-Gaussian amount model (`precip_mean`, Gamma objective). The
  paper does not argue mean versus median.

**Najafi H., Lagerwall G., Obeysekera J., Liu J. (2026).** Multi-quantile regression for
extreme precipitation downscaling. arXiv:2605.12762.
https://arxiv.org/abs/2605.12762

- Shows: pinball-loss heads for p50/p95/p99/p99.9 with conditional-VAE augmentation.
  [abstract]
- Used here for: the upper precipitation quantiles. Its abstract does not describe
  the sample upweighting used here (`EXTREME_SAMPLE_WEIGHT`), which is this
  project's choice.

---

## Evaluation, homogeneity and candidate models

**Jolliffe I.T., Stephenson D.B. (eds) (2003).** *Forecast Verification: A Practitioner's
Guide in Atmospheric Science*, 1st edn. Wiley, Chichester. ISBN 978-0-471-49759-2.

- Used here for: the event scores (POD, FAR, CSI, frequency bias) in §12.3 and the
  legacy LOOCV.

**Alexandersson H. (1986).** A homogeneity test applied to precipitation data. *Journal
of Climatology* 6(6), 661–675. https://doi.org/10.1002/joc.3370060607

- Used here for: the SNHT homogeneity flags in the station archive.

**Vaughan A., Tebbutt W., Hosking J.S., Turner R.E. (2022).** Convolutional conditional
neural processes for local climate downscaling. *Geoscientific Model Development*
15(1), 251–268. https://doi.org/10.5194/gmd-15-251-2022

**Gorishniy Y., Kotelnikov A., Babenko A. (2025).** TabM: advancing tabular deep learning
with parameter-efficient ensembling. *ICLR 2025*. arXiv:2410.24210.

**Baño-Medina J. et al. (2022).** Downscaling multi-model climate projection ensembles
with deep learning (DeepESD): contribution to CORDEX EUR-44. *Geoscientific Model
Development* 15(17), 6747–6758. https://doi.org/10.5194/gmd-15-6747-2022

- Used here for: the candidate models of Step 2 (AGENTS §16). [metadata]

---

## Damage functions and the Delos marble (beta)

**Lipfert F.W. (1989).** Atmospheric damage to calcareous stones: comparison and
reconciliation of recent experimental findings. *Atmospheric Environment* 23(2),
415–429. https://doi.org/10.1016/0004-6981(89)90587-8

- Used here for: the clean-rain ("karst") recession coefficient of 18.8 µm per metre
  of rain, based on calcite solubility at 330 ppm CO₂, in `carbonate_recession`.
  [confirmed in three secondary full texts; the original was not read]

**Coletti C. (2024).** Climate change threats to stone cultural heritage: state of the
art of quantitative damage functions and new challenges for a sustainable future.
*Heritage* 7(6), 3276–3290. https://doi.org/10.3390/heritage7060154

- Shows: a review of quantitative stone damage functions, which reports the Lipfert
  coefficient. [full text]
- Used here for: the coefficient only. The review does not say that the karst term
  dominates in low-pollution settings.

**Grossi C.M., Brimblecombe P., Harris I. (2007).** Predicting long term freeze–thaw
risks on Europe built heritage and archaeological sites in a changing climate.
*Science of the Total Environment* 377(2–3), 273–281.
https://doi.org/10.1016/j.scitotenv.2007.02.014

- Used here for: the freeze-thaw cycle definition in `freeze_thaw_cycles`. [metadata]

**Sabbioni C., Brimblecombe P., Cassar M. (eds) (2010).** *The Atlas of Climate Change
Impact on European Cultural Heritage: Scientific Analysis and Management
Strategies*. Anthem Press, London. ISBN 978-1-84331-798-2.

- Used here for: the salt-crystallization cycles at the halite deliquescence point
  (RH 75.5 %), from the Noah's Ark project ("Global Climate Change Impact on Built
  Heritage and Cultural Landscapes"). [publisher and catalogue]

**Vettor T. et al. (2021).** Delos archaeological marbles: a preliminary geochemistry-
based quarry provenance study. *Archaeometry* 63(5), 907–922.
https://doi.org/10.1111/arcm.12655

- Shows: a portable-XRF geochemistry study with PCA, tested on two artefacts.
  [abstract]
- Used here for: context for the choice of marble constants (Naxian by default). The
  abstract does not list the source quarries.

**Thornthwaite C.W. (1948).** An approach toward a rational classification of climate.
*Geographical Review* 38(1), 55–94. https://doi.org/10.2307/210739

- Used here for: potential evapotranspiration and the aridity index P/PET in
  `projections/ba_postprocessing.py`, including the day-length and month-length
  correction.

**Allen R.G., Pereira L.S., Raes D., Smith M. (1998).** *Crop Evapotranspiration:
Guidelines for Computing Crop Water Requirements*. FAO Irrigation and Drainage Paper
56. FAO, Rome.

- Used here for: daylight hours from latitude and day of year (solar declination,
  sunset hour angle; eqs 24, 25 and 34), which give the Thornthwaite day-length factor.
