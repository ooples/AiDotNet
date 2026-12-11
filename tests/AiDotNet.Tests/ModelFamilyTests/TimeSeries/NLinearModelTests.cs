using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class NLinearModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new NLinearModel<double>();

    // NLinear forecasts the window's last value plus a linear map of the window less its last value: trained to
    // convergence with no regularisation it is the least-squares fit of (next - last) on (window - last).
    public override string? Reference => "sklearn.linear_model.LinearRegression on NLinear(lookback=4) last-value-centred windows";

    // Plain full-batch gradient descent (the default Adam keeps moving by about its learning rate near the
    // minimum) with step 0.5, below 2 / the largest Hessian eigenvalue, for 2000 epochs: the fixture's stored
    // tolerance says why that reaches the least-squares solution. No trend is taken out of the series first.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new NLinearModel<double>(
            new NLinearOptions<double>
            {
                LookbackWindow = reference.Int("lookback"),
                ForecastHorizon = 1,
                Epochs = 2000,
                BatchSize = reference.Train.Length,
                Trend = AiDotNet.Enums.AutoRegressiveTrend.None,
            },
            GradientDescentOptimizer<double, Matrix<double>, Vector<double>>.CreateForFunction(
                new GradientDescentOptimizerOptions<double, Matrix<double>, Vector<double>> { InitialLearningRate = 0.5 }));
}
