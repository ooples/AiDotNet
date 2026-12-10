using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class VARMAModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new VARMAModel<double>();

    // Fitted by exact maximum likelihood with stationarity enforced (as statsmodels VARMAX does), a VARMA model
    // reverts to its mean and cannot continue a trend. Reference_MatchesAStandardEstimator checks its forecasts.
    protected override bool CanCaptureTrend => false;

    public override string? Reference => "statsmodels.tsa.statespace.varmax.VARMAX(order=(1,1), trend='c')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new VARMAModel<double>(new VARMAModelOptions<double> { Lag = 1, MaLag = 1, OutputDimension = 2 });
}
