using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class NLinearModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        // The default window of 336 values is for the long series of the paper; these series have about a hundred.
        => new NLinearModel<double>(new NLinearOptions<double> { LookbackWindow = 24, LearningRate = 0.01, Epochs = 50 });

    // NLinear forecasts the window's last value plus a linear map of the window less its last value: trained to
    // convergence with no regularisation it is the least-squares fit of (next - last) on (window - last).
    public override string? Reference => "sklearn.linear_model.LinearRegression on NLinear(lookback=4) last-value-centred windows";

    // Plain full-batch gradient descent (the default Adam keeps moving by about its learning rate near the
    // minimum) with step 0.5, below 2 / the largest Hessian eigenvalue, for 2000 epochs: the fixture's stored
    // tolerance says why that reaches the least-squares solution. No trend is taken out of the series first.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new NLinearModel<double>(
            new NLinearOptions<double>
            {
                LookbackWindow = reference.Int("lookback"),
                ForecastHorizon = 1,
                Epochs = 2000,
                BatchSize = reference.Train.Length,
                Trend = AiDotNet.Enums.AutoRegressiveTrend.None,
            },
            GradientDescentOptimizer<double, Matrix<double>, Vector<double>>.CreateForFunction(
                new GradientDescentOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.5 }));

    [Fact]
    public void LargeInputLevel_IsNotCarriedByTheIntercept()
    {
        // Windows of 1e20 with targets of 1 normalize to all zeros, so the normalized fit is exactly zero. Adding the
        // gap between the input and target means, (xMean - yMean) / yStd = 1e20, to the prediction left the optimizer
        // to cancel 1e20 with bias steps of order the learning rate, and the forecast stayed near 1e20.
        var model = new NLinearModel<double>(new NLinearOptions<double> { LookbackWindow = 2, Epochs = 5, BatchSize = 2 });
        var x = new Matrix<double>(4, 2);
        var y = new Vector<double>(4);
        for (int i = 0; i < 4; i++)
        {
            x[i, 0] = 1e20;
            x[i, 1] = 1e20;
            y[i] = 1.0;
        }
        model.Train(x, y);

        Assert.Equal(1.0, model.PredictSingle(new Vector<double>(new[] { 1e20, 1e20 })));
    }

    [Fact]
    public void CheckpointWithoutAFormulaIdentifier_KeepsPredictingWithTheLegacyFormula()
    {
        // A checkpoint fitted before the prediction formula changed stores a bias learned under the legacy formula,
        // which added the x-normalized last value unscaled: forecast = yStd·(w·(xn - xn_L) + xn_L + b) + yMean with
        // xn = (x - xMean) / xStd. Read without an identifier, it must keep that formula; written again, it keeps it.
        var model = new NLinearModel<double>(new NLinearOptions<double> { LookbackWindow = 3, Epochs = 20, BatchSize = 4 });
        var x = new Matrix<double>(new[,]
        {
            { 1.0, 2.0, 4.0 }, { 2.0, 4.0, 3.0 }, { 4.0, 3.0, 6.0 }, { 3.0, 6.0, 5.0 }, { 6.0, 5.0, 8.0 }, { 5.0, 8.0, 7.0 },
        });
        var y = new Vector<double>(new[] { 30.0, 60.0, 50.0, 80.0, 70.0, 90.0 });
        model.Train(x, y);
        var window = new Vector<double>(new[] { 2.5, 7.0, 4.0 });

        byte[] current = model.Serialize();
        var reloaded = new NLinearModel<double>(new NLinearOptions<double> { LookbackWindow = 3 });
        reloaded.Deserialize(current);
        Assert.Equal(model.PredictSingle(window), reloaded.PredictSingle(window));

        byte[] legacy = AiDotNet.Tests.UnitTests.TimeSeries.NHiTSModelExactAnswerTests.WithoutStateFormat(
            current, NLinearModel<double>.PredictionFormulaMarker, NLinearModel<double>.CurrentPredictionFormula);
        var old = new NLinearModel<double>(new NLinearOptions<double> { LookbackWindow = 3 });
        old.Deserialize(legacy);

        double Field(string name) => (double)typeof(NLinearModel<double>)
            .GetField(name, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
            .GetValue(old)!;
        var w = (Vector<double>)typeof(NLinearModel<double>)
            .GetField("_w", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
            .GetValue(old)!;
        double xMean = Field("_xMean"), xStd = Field("_xStd"), yMean = Field("_yMean"), yStd = Field("_yStd"), b = Field("_b");
        Assert.NotEqual(xStd, yStd);
        double last = (window[2] - xMean) / xStd, linear = 0.0;
        for (int j = 0; j < 3; j++) linear += w[j] * ((window[j] - xMean) / xStd - last);
        double expectedLegacy = yStd * (linear + last + b) + yMean;
        double expectedCurrent = yStd * (linear + last * xStd / yStd + b) + yMean;

        Assert.Equal(expectedCurrent, model.PredictSingle(window), 1e-9);
        Assert.Equal(expectedLegacy, old.PredictSingle(window), 1e-9);
        Assert.True(Math.Abs(expectedLegacy - expectedCurrent) > 1.0);

        var copy = new NLinearModel<double>(new NLinearOptions<double> { LookbackWindow = 3 });
        copy.Deserialize(old.Serialize());
        Assert.Equal(old.PredictSingle(window), copy.PredictSingle(window));
    }
}
