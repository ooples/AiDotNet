using AiDotNet.Interfaces;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class TiDEModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        // The defaults are the paper's, for its long series (a window of 720); these series have about a hundred values.
        => new TiDEModel<double>(new AiDotNet.Models.Options.TiDEOptions<double>
        {
            LookbackWindow = 24, HiddenSize = 128, DecoderOutputDim = 16, TemporalDecoderHiddenSize = 32,
            DropoutRate = 0.1, LearningRate = 1e-3, Epochs = 50, BatchSize = 32,
        });

    public override ReferenceExemption? ReferenceExemption => new(
        "No library in the reference venv (statsmodels/scipy/sklearn/numpy) implements TiDE (Das et al. 2023; the "
        + "reference implementations need darts/neuralforecast); the exact-answer tests check one Adam step and the "
        + "H-step forecast against a torch float64 replica of the Darts TiDE module (residual encoder and decoder, "
        + "temporal decoder, lookback residual) with the same weights.",
        typeof(AiDotNet.Tests.UnitTests.TimeSeries.TiDEModelExactAnswerTests));
}
