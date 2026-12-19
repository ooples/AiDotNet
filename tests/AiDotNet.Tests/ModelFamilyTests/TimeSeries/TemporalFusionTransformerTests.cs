using AiDotNet.Interfaces;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class TemporalFusionTransformerTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new TemporalFusionTransformer<double>(new AiDotNet.Models.Options.TemporalFusionTransformerOptions<double>
        {
            LookbackWindow = 20,
            ForecastHorizon = 5,
            HiddenSize = 8,
            NumAttentionHeads = 2,
            NumLayers = 1,
            Epochs = 20,
            MaxTrainingTimeSeconds = 10
        });

    public override ReferenceExemption? ReferenceExemption => new(
        "No library in the reference venv (statsmodels/scipy/sklearn/numpy) implements the Temporal Fusion Transformer; "
        + "the exact-answer tests set known weights (GRNs reduced to LayerNorm plus GLU constants, constant softmax "
        + "variable selection, uniform attention) and check PredictSingle against the hand-computed forward pass, "
        + "also after a GetParameters/SetParameters copy.",
        typeof(AiDotNet.Tests.UnitTests.TimeSeries.TemporalFusionTransformerExactAnswerTests));
}
