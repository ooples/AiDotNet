using AiDotNet.Interfaces;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class NeuralNetworkARIMAModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new NeuralNetworkARIMAModel<double>();

    public override ReferenceExemption? ReferenceExemption => new(
        "No library in the reference venv (statsmodels/scipy/sklearn/numpy) implements Zhang's ARIMA + neural-network "
        + "hybrid; the exact-answer tests switch the network correction off (TrainingEpochs = 0), set the ARIMA(1,1,1) "
        + "coefficients through SetParameters and check the forecast against a hand-written conditional AR/MA "
        + "recursion (differences of two equally long histories, which cancel the fitted constant, and the exact "
        + "gain 1 + phi + theta of a shift in the last observation).",
        typeof(AiDotNet.Tests.UnitTests.TimeSeries.NeuralNetworkARIMAModelExactAnswerTests));
}
