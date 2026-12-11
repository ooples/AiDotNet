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
        "No library in the reference venv (statsmodels/scipy/sklearn/numpy; no torch) implements the LSTM-VAE anomaly "
        + "detector; the exact-answer tests set known encoder/decoder LSTM and head weights and check, against hand "
        + "arithmetic, one LSTM cell step, the latent mean and log-variance, the reparametrised sample at a fixed epsilon, "
        + "the decoder reconstruction, the KL term and ELBO loss, and the deterministic mean-latent anomaly score "
        + "(PredictSingle, ComputeAnomalyScores), also after a GetParameters/SetParameters copy.",
        typeof(AiDotNet.Tests.UnitTests.TimeSeries.LSTMVAEExactAnswerTests));
}
