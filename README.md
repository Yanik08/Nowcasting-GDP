# Swiss electricity consumption and GDP through the 2022/23 energy-saving period
## Background

GDP is published once per quarter. The first estimate comes about six weeks after the quarter ends, and the full figures after about two months. Electricity consumption is measured every 15 minutes. It could therefore say something about the economy earlier than GDP does.

There are two problems. Electricity consumption depends a lot on the weather and on the calendar. It can also change for reasons that have nothing to do with output. In winter 2022/23, Swiss households and firms were asked to save electricity. If consumption falls because people save, the signal can be wrong about GDP.

## Questions

1. How far was consumption below normal in winter 2022/23, once weather and calendar are taken into account?
2. How closely does this adjusted signal follow GDP growth?
3. Does it help to nowcast GDP growth?
4. Did it mislead in 2022/23?

A nowcast is an estimate of the current quarter, made before the official figure is published.

## Method

**Step 1: normal consumption.** A daily regression explains consumption with temperature, sunshine, weekdays, holidays, the season and a trend. It is estimated on 2010 to 2021. The difference between actual and predicted consumption is the gap. A neural network does the same job as a check, because it can find effects that are not linear. Its size is chosen on five years of data, 2015 to 2019.

**Step 2: link with GDP.** The adjusted consumption is turned into a quarterly growth rate and compared with GDP growth. Both are measured against the same quarter a year earlier.

**Step 3: nowcasts.** Each quarter gets three nowcasts, one after each month of data. The models only use quarters for which GDP was already published. The regression and the neural network are also estimated again each year, so that a nowcast does not use later years. The benchmark is an AR(1) model, which uses only the latest known GDP growth. I then add the electricity signal and check if the error gets smaller. The differences are tested with Diebold-Mariano tests. AR(1) is also compared with a random walk and the historical mean. Other tests check each nowcast on its own, for example if its mean error is zero.

All nowcasts are done twice, with and without the COVID years 2020 and 2021 in the estimation. These two years have a strong effect on the results.

**Extra checks.** A lasso model chooses between past GDP growth, the weekly economic activity index (WEA) of SECO and the electricity signal. WEA and the KOF Economic Barometer are also used alone, as references. WEA already contains electricity data, so it is not an independent comparison.

## Results

**Consumption in winter 2022/23.** It was 2.1% below normal with the regression and 3.2% with the neural network. Earlier winters also differ from the prediction, so the uncertainty is large. The 95% range for the regression goes from -5.3% to 1.1%. The gap was larger at night (3.0%) than during the day. It was also larger on mild days than on cold days.

**Link with GDP.** Outside the COVID years and the energy-saving period, the correlation with GDP growth is 0.32 for the regression signal and 0.35 for the neural network signal. Without the weather adjustment it is only 0.08. The adjustment helps, but the link stays weak. For WEA the correlation is 0.72.

**Nowcasts.** The electricity signal does not improve the AR(1) model significantly in any test. In normal times and without the COVID years in the estimation, the nowcasts are unbiased. With the COVID years, the nowcasts with the adjusted signals move too much.

**The energy-saving period.** With the COVID years in the estimation, the electricity signal pointed to a clear fall in GDP. This did not happen. The error at the third nowcast date went from 0.6 points with AR(1) alone to 3.4 points with the regression signal added. Without the COVID years the model gives electricity very little weight, and the error stays below 1 point.

**GDP known at the time.** GDP figures are revised later. For the fourth quarter of 2022, growth was first published as 0.7% and is now 1.6%. I repeated the test with the figures known at the time. The conclusion on electricity is the same.

**Nowcast for the fourth quarter of 2026.** My nowcast is GDP growth of 2.2% compared with a year earlier. It uses AR(1) and the regression signal, without the COVID years, and electricity data for October and November. The typical error of this model in normal times is about 0.7 points. This gives a 90% range from 1.0% to 3.3%, if the quarter is a normal one. The nowcast was made in December 2026, before the official figure was published.

## Paper and recording

- The paper is in `paper.pdf`.
- The recording is here : https://unils-my.sharepoint.com/:v:/r/personal/yanik_bittel_unil_ch/_layouts/15/stream.aspx?id=%2Fpersonal%2Fyanik_bittel_unil_ch%2FDocuments%2FADA%20-%202026.mp4&share=cQqLt6IGUVAORaL-8UZevVxiEgUDA22fFdF4Eyd2F_B1nGA2pA&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0

## Files

The notebooks are in the folder `code`. Run them in this order. Each one uses files saved by the ones before.

1. `01 Data Loading and Cleaning.ipynb` downloads the data and saves clean files in `data/processed`.
2. `02 Descriptive Analysis.ipynb` looks at the data before any model. It saves the figure on consumption and temperature.
3. `03 Weather and Calendar Adjustment.ipynb` estimates the regression and measures the gap. It also tests other model choices, earlier winters, the time of day, and cold and mild days.
4. `04 Neural Network Comparison.ipynb` chooses and trains the neural network and compares it with the regression and with simple baselines.
5. `05 Nowcasting.ipynb` compares the signal with GDP, makes the nowcasts and runs the tests. The nowcast for the fourth quarter of 2026 is at the end.

The other files are:

- `code/nowcast_utils.py`: functions used by the notebooks, for example the models, the nowcasts and the tests.
- `requirements.txt`: the packages needed.
- `data`: created by notebook 01, not in the repository (see below).
- `results/figures`: the figures of the paper, as PDF.
- `results/tables`: the tables of the paper, as LaTeX files.

Notebooks 02 to 05 save the figures and tables when they are run. The name of each file is in the cell that makes it.

## How to run

I used Python 3.14. First download the repository and install the packages:

```bash
git clone https://github.com/Yanik08/Nowcasting-GDP.git
cd Nowcasting-GDP
pip install -r requirements.txt
```

Then open the notebooks, for example in VS Code, and run them from top to bottom. You can also run a notebook from the terminal:

```bash
cd code
jupyter nbconvert --to notebook --execute --inplace "01 Data Loading and Cleaning.ipynb"
```

Notebook 01 needs an internet connection. It downloads about 500 MB, which can take around 10 minutes. Notebooks 02, 03 and 05 take about one minute or less each. Notebook 04 takes about two minutes, because it trains 320 small networks to choose one.

I ran everything on a laptop with an Apple M4 chip. No GPU or other special hardware is needed.

## Data

The data is not in this repository, because the Swissgrid data is protected by copyright. Notebook 01 downloads everything from the official sources and keeps a copy in `data/raw`, in a folder with the date. If a link no longer works, the notebook gives the page where the file can be found.

- **Electricity consumption:** [Swissgrid](https://www.swissgrid.ch/en/home/operation/grid-data/generation.html), every 15 minutes since 2010. Copyright Swissgrid AG, used here with citation.
- **GDP:** [SECO](https://www.seco.admin.ch/en/gross-domestic-product), quarterly, adjusted for season, calendar and sport events. The [past releases](https://www.seco.admin.ch/en/further-information-gdp) are also used. Copyright Swiss federal authorities, used here with citation.
- **Weekly economic activity index (WEA):** [SECO](https://www.seco.admin.ch/en/index-weekly-economic-activity). Same terms as GDP.
- **Temperature and sunshine:** [MeteoSwiss](https://opendatadocs.meteoswiss.ch/a-data-groundbased/a1-automatic-weather-stations), daily, for Zurich, Geneva, Basel, Bern and Lugano. Free to use if the source is cited.
- **Economic Barometer:** [KOF, ETH Zurich](https://kof.ethz.ch/en/forecasts-and-indicators/indicators/kof-economic-barometer.html), monthly, with all past releases. Protected by copyright, can be copied for private, scientific and non-commercial use.
- **Solar capacity:** [Swiss Federal Office of Energy](https://opendata.swiss/en/dataset/elektrizitatsproduktionsanlagen). Free to use if the source is cited.

The results in this repository use the data downloaded on 21 December 2026. The sources update and revise their data. If you run notebook 01 again, the numbers can change.

## Limits

- Only today's version of the electricity data and of WEA is available. The figures known at the time may have been different.
- The number of quarters is small, so small improvements are hard to detect.
- The energy-saving period is only three quarters long.
- The gap shows that consumption was lower than expected. It does not show why.
- Solar panels grew fast after 2021. The regression takes them into account, but the models were estimated on years with much less solar power.
