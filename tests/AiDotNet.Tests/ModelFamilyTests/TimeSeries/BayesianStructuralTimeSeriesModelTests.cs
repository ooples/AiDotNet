using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class BayesianStructuralTimeSeriesModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new BayesianStructuralTimeSeriesModel<double>();

    // The point forecast is the Kalman filter of the structural model at the posterior mode of its variances; the
    // reference computes the same posterior with statsmodels' UnobservedComponents likelihood.
    public override string? Reference =>
        "statsmodels UnobservedComponents(level='local linear trend', seasonal=12) + bsts inverse-gamma priors (posterior mode)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new BayesianStructuralTimeSeriesModel<double>(new BayesianStructuralTimeSeriesOptions<double>
        {
            IncludeTrend = true,
            SeasonalPeriods = new List<int> { 12 },
            IncludeRegression = false,
            UseAutomaticPriors = true,
            LevelSmoothingPrior = 0.01,
            TrendSmoothingPrior = 0.01,
            SeasonalSmoothingPrior = 0.01,
            InitialLevelValue = 0.0,
            InitialTrendValue = 0.0,
            MaxIterations = 2000,
            ConvergenceTolerance = 1e-12,
        });
}
