using System;
using System.Linq;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Reference checks for the filters the unobserved components model initializes its cycle with.
/// </summary>
public class UnobservedComponentsReferenceTests
{
    private const double Tolerance = 1e-9;

    private static UnobservedComponentsModel<double, Matrix<double>, Vector<double>> Model() => new();

    [Fact]
    [Trait("category", "unit")]
    public void Hodrick_prescott_trend_matches_statsmodels_hpfilter()
    {
        // statsmodels.tsa.filters.hp_filter.hpfilter(x, lamb=10)[1]
        var x = new Vector<double>(12);
        for (int t = 0; t < 12; t++)
        {
            x[t] = Math.Sin(0.9 * t) + (0.1 * t * t) - (0.4 * Math.Cos(2.3 * t));
        }

        double[] expected =
        {
            -0.09509580768590774, 0.33416742767032376, 0.7329402437951444, 1.1522992105040522,
            1.711897737398252, 2.5162682970469135, 3.6534952888060603, 5.092951080210395,
            6.70814946604045, 8.391955835107082, 10.049761809106625, 11.665793091359202
        };

        var trend = Model().HodrickPrescottFilter(x, 10.0);
        Assert.Equal(expected.Length, trend.Length);
        for (int t = 0; t < expected.Length; t++)
        {
            Assert.Equal(expected[t], trend[t], Tolerance);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Exact_diffuse_likelihood_and_forecast_match_statsmodels()
    {
        // statsmodels UnobservedComponents(y, level='local linear trend', seasonal=12) with ssm.initialize_diffuse(),
        // smooth([1, 2, 50, 16]) on the airline passengers 1949-1958: llf and forecast(3). (The model used to filter
        // with an identity transition from a known start; it now fits this structural model, so the check is of the
        // structural filter itself.)
        double[] y = AiDotNet.Tests.ModelFamilyTests.Base.TimeSeriesReferenceFixture.Get(
            "statsmodels.tsa.statespace.structural.UnobservedComponents(level='local linear trend', seasonal=12)").Train;
        var structure = new StructuralTimeSeriesLikelihood.Structure(12, false, 0.0, 0.0);
        double[] parameters = { 1.0, 2.0, 50.0, 16.0 };

        double logLikelihood = StructuralTimeSeriesLikelihood.LogLikelihood(structure, parameters, y, out double[] state, out _);
        double[] forecast = StructuralTimeSeriesLikelihood.Forecast(structure, parameters, state, 3);

        Assert.Equal(-445.56668129218315, logLikelihood, 1e-8);
        double[] expected = { 325.88537341771575, 290.2097209644266, 316.6902626649049 };
        for (int h = 0; h < expected.Length; h++)
        {
            Assert.Equal(expected[h], forecast[h], 1e-8);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void One_step_predictions_step_over_missing_values_as_statsmodels()
    {
        // statsmodels 0.15.0, UnobservedComponents(y, level='local linear trend', seasonal=12, use_exact_diffuse=True)
        // .smooth([1, 2, 50, 16]) on 1949-1953 of the same series with three months missing: fittedvalues,
        // level.smoothed, forecast(3) and filter_results.nobs_diffuse.
        double[] y = AiDotNet.Tests.ModelFamilyTests.Base.TimeSeriesReferenceFixture.Get(
            "statsmodels.tsa.statespace.structural.UnobservedComponents(level='local linear trend', seasonal=12)").Train.Take(60).ToArray();
        y[5] = y[30] = y[31] = double.NaN;
        var structure = new StructuralTimeSeriesLikelihood.Structure(12, false, 0.0, 0.0);
        double[] parameters = { 1.0, 2.0, 50.0, 16.0 };
        var predictions = new double[60];

        StructuralTimeSeriesLikelihood.Filter(structure, parameters, y, predictions, out double[] state, out _, out int startUp);
        double[] forecast = StructuralTimeSeriesLikelihood.Forecast(structure, parameters, state, 3);
        double[][] smoothed = StructuralTimeSeriesLikelihood.Smooth(structure, parameters, y, 1e9);

        Assert.Equal(18, startUp);
        double[] actual = new[] { 20, 31, 32, 45, 59 }.Select(t => predictions[t]).Concat(forecast).ToArray();
        double[] expected =
        {
            164.16615362018902, 195.82344848153787, 183.49846500772318, 187.27488708128632, 192.7543572754615,
            193.95837689305594, 185.80029833550546, 210.43803307161193,
        };
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 1e-8);
        // The smoother starts from a large variance instead of an unknown level.
        double[] level = { 121.13095483071166, 167.9910745505638, 170.3429547006571, 189.13939875064435 };
        int[] times = { 5, 30, 31, 40 };
        for (int i = 0; i < level.Length; i++) Assert.Equal(level[i], smoothed[times[i]][0], 1e-4);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Half_seasonal_indices_divide_by_the_true_occurrence_counts()
    {
        // Period 2 over 5000 points: each position occurs 2500 times. Position 0 is 1 at its first 100 occurrences and
        // 0 after, position 1 always 0, so the indices are 100 / 2500 = 0.04 and 0, centred to +0.02 / -0.02. Counting
        // the occurrences as a 0/1 sum in Half stopped at 2048 and gave +-0.0244.
        const int n = 5000;
        var model = new UnobservedComponentsModel<Half, Matrix<Half>, Vector<Half>>(
            new AiDotNet.Models.Options.UnobservedComponentsOptions<Half, Matrix<Half>, Vector<Half>> { SeasonalPeriod = 2 });
        var y = new Vector<Half>(n);
        for (int t = 0; t < 200; t += 2) y[t] = (Half)1;

        var seasonal = model.InitializeSeasonal(y, new Vector<Half>(n));

        for (int t = 0; t < n; t += 997)
        {
            Assert.Equal(t % 2 == 0 ? 0.02 : -0.02, (double)seasonal[t], 1e-3);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Half_seasonal_sums_of_large_values_do_not_overflow()
    {
        // Period 2 over 400 points: position 0 is always 1000, position 1 always 0, so the indices are 1000 and 0,
        // centred to +500 / -500. Position 0's sum (200 x 1000 = 200,000) is past Half's 65,504; summed in Half it was
        // infinite and every index NaN or infinite.
        const int n = 400;
        var model = new UnobservedComponentsModel<Half, Matrix<Half>, Vector<Half>>(
            new AiDotNet.Models.Options.UnobservedComponentsOptions<Half, Matrix<Half>, Vector<Half>> { SeasonalPeriod = 2 });
        var y = new Vector<Half>(n);
        for (int t = 0; t < n; t += 2) y[t] = (Half)1000;

        var seasonal = model.InitializeSeasonal(y, new Vector<Half>(n));

        for (int t = 0; t < n; t += 37)
        {
            Assert.Equal(t % 2 == 0 ? 500.0 : -500.0, (double)seasonal[t]);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Band_pass_keeps_both_halves_of_the_spectrum_as_numpy()
    {
        // X = np.fft.fft(x); f = np.minimum(k, n - k) / n; np.real(np.fft.ifft(X * ((f >= 1/8) & (f <= 1/4)))).
        // The period-6 and period-4 components pass at full amplitude; the trend and the period-2.4 term do not.
        var x = new Vector<double>(12);
        for (int t = 0; t < 12; t++)
        {
            x[t] = Math.Sin(2 * Math.PI * t / 6) + (0.5 * Math.Sin(2 * Math.PI * t / 2.4)) + (0.3 * t);
        }

        double[] expected =
        {
            -0.6, -0.033974596215561315, 0.8660254037844386, 0.6, -0.5660254037844383, -0.8660254037844385,
            0.0, 0.5660254037844383, 0.2660254037844386, 0.0, 0.033974596215561384, -0.2660254037844386
        };

        var filtered = Model().BandPassFilter(x, 4, 8);
        Assert.Equal(expected.Length, filtered.Length);
        for (int t = 0; t < expected.Length; t++)
        {
            Assert.Equal(expected[t], filtered[t], Tolerance);
        }
    }
    private static UnobservedComponentsModel<double, Matrix<double>, Vector<double>> TrainedLocalLinearTrend(
        AiDotNet.Models.Options.UnobservedComponentsOptions<double, Matrix<double>, Vector<double>> options)
    {
        const int n = 40;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int t = 0; t < n; t++)
        {
            x[t, 0] = t;
            y[t] = 10.0 + (0.5 * t) + Math.Sin(0.7 * t);
        }

        var model = new UnobservedComponentsModel<double, Matrix<double>, Vector<double>>(options);
        model.Train(x, y);
        return model;
    }

    [Fact]
    [Trait("category", "unit")]
    public void Forecast_uses_the_fitted_layout_when_the_options_change_after_training()
    {
        // Fitted with no seasonal and no cycle: three parameters. Turning IncludeCycle on afterwards used to make the
        // filter read a cycle frequency at index 4 and both forecast overloads threw.
        var options = new AiDotNet.Models.Options.UnobservedComponentsOptions<double, Matrix<double>, Vector<double>>
        {
            OptimizeParameters = false,
        };
        var model = TrainedLocalLinearTrend(options);
        var history = new Vector<double>(new[] { 1.0, 2.0, 3.5, 4.0, 5.5, 6.0 });
        var before = model.Forecast(3);
        var beforeHistory = model.Forecast(history, 3);

        options.IncludeCycle = true;
        var after = model.Forecast(3);
        var afterHistory = model.Forecast(history, 3);

        for (int h = 0; h < 3; h++)
        {
            Assert.False(double.IsNaN(before[h]) || double.IsInfinity(before[h]));
            Assert.Equal(before[h], after[h]);
            Assert.Equal(beforeHistory[h], afterHistory[h]);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void Forecast_rejects_an_empty_history()
    {
        // An empty history leaves the filter at its zero starting mean; it used to return three zeros.
        var model = TrainedLocalLinearTrend(
            new AiDotNet.Models.Options.UnobservedComponentsOptions<double, Matrix<double>, Vector<double>> { OptimizeParameters = false });

        Assert.Throws<ArgumentException>(() => model.Forecast(new Vector<double>(0), 3));
    }
}
