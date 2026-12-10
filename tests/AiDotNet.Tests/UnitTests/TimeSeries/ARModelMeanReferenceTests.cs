using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Hand-derived reference for an AR model with a constant: y[t] = c + φ·y[t-1], with c and φ fitted
/// jointly by least squares (statsmodels AutoReg with trend 'c').
/// </summary>
public class ARModelMeanReferenceTests
{
    // y = [1, 3, 2, 4, 3, 5]. Regress y[1..5] = [3, 2, 4, 3, 5] on [1, y[0..4] = [1, 3, 2, 4, 3]]:
    // x̄ = 2.6, ȳ = 3.4, Sxy = -0.2, Sxx = 5.2, so φ = -1/26 and c = ȳ - φ·x̄ = 3.5.
    // One step:  ŷ₆ = c + φ·y₅ = 3.5 - 5/26 = 43/13.
    // Two steps: ŷ₇ = c + φ·ŷ₆ = 3.5 - 43/338 = 570/169.
    private static readonly double[] Series = { 1, 3, 2, 4, 3, 5 };

    private const double OneStep = 43.0 / 13.0;
    private const double TwoStep = 570.0 / 169.0;
    private const double ConstantPhi = 7.5 * 7.5 / (1 + 7.5 * 7.5);
    private const double ConstantIntercept = 7.5 / (1 + 7.5 * 7.5);

    private static ARModel<double> TrainAR1()
    {
        var model = new ARModel<double>(new ARModelOptions<double> { AROrder = 1 });
        var x = new Matrix<double>(Series.Length, 1);
        for (int i = 0; i < Series.Length; i++)
        {
            x[i, 0] = i;
        }

        model.Train(x, new Vector<double>(Series));
        return model;
    }

    [Fact]
    public void Forecast_AppliesInterceptAndCoefficient()
    {
        var model = TrainAR1();

        var forecast = model.Forecast(new Vector<double>(Series), 2);

        Assert.Equal(2, forecast.Length);
        Assert.Equal(OneStep, forecast[0], 10);
        Assert.Equal(TwoStep, forecast[1], 10);
    }

    [Fact]
    public void PredictSingle_AppliesInterceptAndCoefficient()
    {
        var model = TrainAR1();

        Assert.Equal(OneStep, model.PredictSingle(new Vector<double>(Series)), 10);
    }

    [Fact]
    public void ConstantNonzeroSeries_PreservesInterceptAndParameterLayoutAcrossSerializeAndClone()
    {
        var untrained = new ARModel<double>(new ARModelOptions<double> { AROrder = 1 });
        Assert.Equal(0, untrained.ParameterCount);

        var constantSeries = new[] { 7.5, 7.5, 7.5, 7.5, 7.5, 7.5 };
        var x = new Matrix<double>(constantSeries.Length, 1);
        for (int i = 0; i < constantSeries.Length; i++)
        {
            x[i, 0] = i;
        }

        var trained = new ARModel<double>(new ARModelOptions<double> { AROrder = 1 });
        trained.Train(x, new Vector<double>(constantSeries));

        // Parameter surface is _arCoefficients (AROrder = 1) + _trainedSeries buffer (6);
        // _intercept is [FittedParameter(InputSized = true)] so it adds 0 flat parameter slots.
        int expectedParameterCount = 1 + constantSeries.Length;
        Assert.Equal(expectedParameterCount, trained.ParameterCount);
        Assert.Equal(expectedParameterCount, trained.GetParameters().Length);
        var arCoeffs = (Vector<double>)trained.GetModelMetadata().AdditionalInfo["ARCoefficients"];
        Assert.Single(arCoeffs);
        // The design [1, y[t-1]] is rank deficient for a constant series, so (like statsmodels' pinv OLS)
        // the fit is the minimum-norm solution of c + 7.5·φ = 7.5: φ = 7.5² / (1 + 7.5²), c = 7.5 / (1 + 7.5²).
        Assert.Equal(ConstantPhi, arCoeffs[0], 10);

        var query = new Vector<double>(new[] { 7.5, 7.5, 7.5 });
        var zeroQuery = new Vector<double>(new[] { 0.0, 0.0, 0.0 });
        AssertConstantForecast(trained, query, zeroQuery, 7.5);

        byte[] payload = trained.Serialize();
        var reloaded = new ARModel<double>(new ARModelOptions<double> { AROrder = 1 });
        reloaded.Deserialize(payload);
        Assert.Equal(expectedParameterCount, reloaded.ParameterCount);
        AssertConstantForecast(reloaded, query, zeroQuery, 7.5);

        var cloned = (ARModel<double>)trained.Clone();
        Assert.Equal(expectedParameterCount, cloned.ParameterCount);
        AssertConstantForecast(cloned, query, zeroQuery, 7.5);

        var deepCopied = (ARModel<double>)trained.DeepCopy();
        Assert.Equal(expectedParameterCount, deepCopied.ParameterCount);
        AssertConstantForecast(deepCopied, query, zeroQuery, 7.5);
    }

    [Fact]
    public void NonConstantSeries_PreservesInterceptAcrossSerializeAndClone()
    {
        var trained = TrainAR1();
        int expectedParameterCount = 1 + Series.Length;
        Assert.Equal(expectedParameterCount, trained.ParameterCount);

        var reloaded = new ARModel<double>(new ARModelOptions<double> { AROrder = 1 });
        reloaded.Deserialize(trained.Serialize());

        var cloned = (ARModel<double>)trained.Clone();

        foreach (var candidate in new[] { reloaded, cloned })
        {
            Assert.Equal(expectedParameterCount, candidate.ParameterCount);
            var forecast = candidate.Forecast(new Vector<double>(Series), 2);
            Assert.Equal(OneStep, forecast[0], 10);
            Assert.Equal(TwoStep, forecast[1], 10);
            Assert.Equal(OneStep, candidate.PredictSingle(new Vector<double>(Series)), 10);
        }
    }

    private static void AssertConstantForecast(
        ARModel<double> model,
        Vector<double> constantHistory,
        Vector<double> zeroHistory,
        double expectedMean)
    {
        var forecast = model.Forecast(constantHistory, 2);
        Assert.Equal(2, forecast.Length);
        Assert.Equal(expectedMean, forecast[0], 10);
        Assert.Equal(expectedMean, forecast[1], 10);
        Assert.Equal(expectedMean, model.PredictSingle(constantHistory), 10);
        Assert.Equal(ConstantIntercept, model.PredictSingle(zeroHistory), 10);
    }
}
