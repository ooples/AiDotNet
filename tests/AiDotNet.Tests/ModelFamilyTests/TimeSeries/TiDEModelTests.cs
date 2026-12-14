using AiDotNet.Interfaces;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class TiDEModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new TiDEModel<double>();

    public override ReferenceExemption? ReferenceExemption => new(
        "No library in the reference venv (statsmodels/scipy/sklearn/numpy) implements TiDE (Das et al. 2023; the "
        + "reference implementations need torch/darts/neuralforecast); the exact-answer tests set known encoder, "
        + "decoder and residual weights and check PredictSingle against a hand computation of "
        + "W2*ReLU(W1 x + b1) + b2 + Wr x + br on the per-position-normalised window, denormalised by the target "
        + "mean/std, with one hidden unit active and one inactive.",
        typeof(AiDotNet.Tests.UnitTests.TimeSeries.TiDEModelExactAnswerTests));
}
