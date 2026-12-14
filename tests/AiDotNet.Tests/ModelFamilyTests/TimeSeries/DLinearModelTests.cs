using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class DLinearModelTests : TimeSeriesModelTestBase
{
    // The generated scaffold's configuration, kept for the family invariants.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new DLinearModel<double>(new DLinearOptions<double>
        {
            LookbackWindow = 24, ForecastHorizon = 1, MovingAverageKernel = 3,
            LearningRate = 0.0001, Epochs = 100, BatchSize = 8,
        });

    // DLinear's two linear maps over the moving-average trend and the remainder of each window are, together, one
    // linear map of the window: trained to convergence with no regularisation it is the least-squares fit of the
    // next value on the windows' seasonal and trend parts.
    public override string? Reference => "sklearn.linear_model.LinearRegression on DLinear(lookback=4, kernel=3) decomposed windows";

    // Full-batch gradient descent (one batch holds every window) with step 0.5, below 2 / the largest Hessian
    // eigenvalue, run for 2000 epochs: the fixture's stored tolerance says why that reaches the least-squares
    // solution. No trend is taken out of the series first, as the reference fits the series as it is.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new DLinearModel<double>(new DLinearOptions<double>
        {
            LookbackWindow = reference.Int("lookback"),
            MovingAverageKernel = reference.Int("moving_average_kernel"),
            ForecastHorizon = 1,
            LearningRate = 0.5,
            Epochs = 2000,
            BatchSize = reference.Train.Length,
            Trend = AiDotNet.Enums.AutoRegressiveTrend.None,
        });
}
