using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class NHiTSModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new NHiTSModel<double>(new AiDotNet.Models.Options.NHiTSOptions<double>
        {
            NumStacks = 2,
            NumBlocksPerStack = 1,
            LookbackWindow = 20,
            ForecastHorizon = 5,
            HiddenLayerSize = 16,
            NumHiddenLayers = 1,
            PoolingKernelSizes = new[] { 4, 1 },
            PoolingModes = new[] { NHiTSPoolingMode.MaxPool, NHiTSPoolingMode.AvgPool },
            InterpolationModes = new[] { NHiTSInterpolationMode.Linear, NHiTSInterpolationMode.Linear },
            MaxTrainingTimeSeconds = 5
        });

    public override ReferenceExemption? ReferenceExemption => new(
        "N-HiTS is implemented only in torch-based libraries (neuralforecast, darts); none of them is in the reference venv (statsmodels/scipy/sklearn/numpy only), so there is no fixture. The exact-answer tests set every parameter and check ForecastHorizon/PredictSingle/Predict against hand-computed two-stack, two-block forwards: ceil-mode max and average pooling (a short oldest window), the doubly residual backcast subtraction between blocks, and linear and cubic interpolation of 2 forecast knots onto a 4-step horizon (torch F.interpolate, align_corners=False).",
        typeof(AiDotNet.Tests.UnitTests.TimeSeries.NHiTSModelExactAnswerTests));
}
