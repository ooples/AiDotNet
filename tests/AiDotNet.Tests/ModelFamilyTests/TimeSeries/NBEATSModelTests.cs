using AiDotNet.Interfaces;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Fixtures;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

// R2_ShouldBePositive_OnTrendData gives the optimizer a fixed
// MaxTrainingTimeSeconds budget to fit a synthetic trend+seasonal
// signal. Under xUnit's default parallel execution this budget gets
// shared across 4 threads on 2-core CI runners, leaving only ~1.25 s
// of real CPU — not enough Adam steps to converge past R² = 0. Placing
// NBEATS in the ConvergenceSensitive collection ensures the full wall-
// clock budget translates to full CPU availability without being a
// timeout-bump hack (the model's compute is still the only variable).
[Collection(ConvergenceSensitiveCollection.Name)]
public class NBEATSModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new NBEATSModel<double>(new AiDotNet.Models.Options.NBEATSModelOptions<double>
        {
            NumStacks = 2,
            NumBlocksPerStack = 1,
            LookbackWindow = 10,
            ForecastHorizon = 5,
            HiddenLayerSize = 16,
            NumHiddenLayers = 1,
            MaxTrainingTimeSeconds = 5
        });

    public override ReferenceExemption? ReferenceExemption => new(
        "N-BEATS is implemented only in torch-based libraries (pytorch-forecasting, darts, neuralforecast); none of them is in the reference venv (statsmodels/scipy/sklearn/numpy only), so there is no fixture. The exact-answer tests set every parameter and check PredictSingle/ForecastHorizon against a hand-computed two-block doubly-residual forward (ReLU MLP, generic V_b/V_f bases, block 1 fed x minus block 0 backcast, forecasts summed).",
        typeof(AiDotNet.Tests.UnitTests.TimeSeries.NBEATSModelExactAnswerTests));

    [Fact]
    public void Train_SeriesShorterThanOneWindow_Throws()
    {
        // LookbackWindow 10 + ForecastHorizon 5 needs 15 values; 12 give no training window, which used to
        // return after zero steps and mark the random-weight model trained.
        var model = CreateModel();
        var x = new Matrix<double>(12, 1);
        var y = new Vector<double>(12);
        for (int i = 0; i < 12; i++) { x[i, 0] = i; y[i] = System.Math.Sin(i * 0.5); }

        var error = Assert.Throws<System.ArgumentException>(() => model.Train(x, y));
        Assert.Contains("at least 15 values", error.Message);
    }
}
