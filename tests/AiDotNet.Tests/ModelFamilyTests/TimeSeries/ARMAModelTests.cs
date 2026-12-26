using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class ARMAModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        // The family's series rise and repeat, which the default constant alone does not describe.
        => new ARMAModel<double>(new ARMAOptions<double> { Trend = AiDotNet.Enums.AutoRegressiveTrend.Auto });

    public override string? Reference => "statsmodels.tsa.arima.model.ARIMA(order=(1,0,1), trend='c')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new ARMAModel<double>(new ARMAOptions<double>
        {
            // The constant level is the default, as in statsmodels.
            AROrder = 1, MAOrder = 1,
        });

    protected override IReadOnlyDictionary<string, double> FittedParameters(IFullModel<double, Matrix<double>, Vector<double>> model)
    {
        return new Dictionary<string, double>
        {
            ["ar.L1"] = MetadataValues(model, "ARCoefficients")[0], ["ma.L1"] = MetadataValues(model, "MACoefficients")[0],
        };
    }

    [Fact(Timeout = 300000)]
    public async Task The_conditional_fallback_is_refined_with_the_configured_iterations_and_tolerance()
    {
        await Task.Yield();
        // ARMA(129, 1) has a state of 129, past ArimaMaximumLikelihood.MaxStateDimension, so the exact likelihood is
        // not attempted and the conditional (Hannan-Rissanen) fit is the model. ARMA always refined that fit with its
        // MaxIterations and Tolerance; the shared fallback dropped them and kept the unrefined first estimate.
        const int p = 129, n = 600, iterations = 4;
        const double tolerance = 1e-6;
        var random = new Random(2869);
        var e = new double[n + 1];
        for (int t = 0; t <= n; t++) e[t] = random.NextDouble() - 0.5;
        var series = new double[n];
        for (int t = 0; t < n; t++) series[t] = 5.0 + e[t + 1] + 0.6 * e[t];

        var x = new Matrix<double>(n, 1);
        for (int t = 0; t < n; t++) x[t, 0] = t;
        var model = new ARMAModel<double>(new ARMAOptions<double>
        {
            AROrder = p, MAOrder = 1, MaxIterations = iterations, Tolerance = tolerance,
            Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant,
        });
        model.Train(x, new Vector<double>(series));

        double mean = ArimaEstimation.Mean(series);
        double[] deviations = series.Select(v => v - mean).ToArray();
        int[] arLags = Enumerable.Range(1, p).ToArray();
        var refined = ArimaEstimation.FitArma(deviations, arLags, new[] { 1 }, constant: false, iterations, tolerance);
        var unrefined = ArimaEstimation.FitArma(deviations, arLags, new[] { 1 }, constant: false);
        Assert.NotEqual(unrefined.Ma[0], refined.Ma[0]);

        double[] ar = MetadataValues(model, "ARCoefficients");
        double[] ma = MetadataValues(model, "MACoefficients");
        Assert.Equal(p, ar.Length);
        for (int i = 0; i < p; i++) Assert.Equal(refined.Ar[i], ar[i], 10);
        Assert.Equal(refined.Ma[0], ma[0], 10);
    }
}
