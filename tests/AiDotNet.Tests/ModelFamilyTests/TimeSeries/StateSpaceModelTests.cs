using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class StateSpaceModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new StateSpaceModel<double>();

    // EM's fixed point is the maximum of the likelihood, which the reference computes directly.
    public override string? Reference => "statsmodels MLEModel(x_t = a x_{t-1} + w, y_t - mean = h x_t + v, x_0 ~ N(0, 1))";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new StateSpaceModel<double>(new StateSpaceModelOptions<double>
        {
            StateSize = 1,
            ObservationSize = 1,
            // The reference removes the training mean (the constant baseline) before the state-space fit.
            Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant,
            SeasonalPeriod = 0,
            // EM converges linearly; run it to the reference's stopping point instead of the default 1e-6.
            MaxIterations = 200000,
            Tolerance = 1e-10,
        });
}
