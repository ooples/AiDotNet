using AiDotNet.Interfaces;
using AiDotNet.TimeSeries.AnomalyDetection;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class LSTMVAETests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new LSTMVAE<double>();

    // LSTMVAE is an anomaly detector — returns reconstruction errors, not forecasts
    protected override bool IsForecastingModel => false;
    protected override bool CanCaptureTrend => false;

    public override ReferenceExemption? ReferenceExemption => new(
        "No library in the reference venv (statsmodels/scipy/sklearn/numpy) implements the LSTM-VAE anomaly detector; "
        + "the exact-answer tests set known encoder/decoder weights and check the deterministic mean-latent "
        + "reconstruction-error score (PredictSingle, ComputeAnomalyScores) against a hand computation, also after a "
        + "GetParameters/SetParameters copy.",
        typeof(AiDotNet.Tests.UnitTests.TimeSeries.LSTMVAEExactAnswerTests));
}
