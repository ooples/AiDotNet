using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class SARIMAModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SARIMAModel<double>(new AiDotNet.Models.Options.SARIMAOptions<double>
        {
            P = 1,
            D = 1,              // first-difference to remove the linear trend in the test data
            Q = 1,
            SeasonalP = 1,
            SeasonalQ = 1,
            SeasonalPeriod = 20 // Match test data's seasonal period
        });

    public override string? Reference => "statsmodels.tsa.statespace.sarimax.SARIMAX(order=(0,1,1), seasonal_order=(0,1,1,12))";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new SARIMAModel<double>(new SARIMAOptions<double>
        {
            P = 0, D = 1, Q = 1, SeasonalP = 0, SeasonalD = 1, SeasonalQ = 1, SeasonalPeriod = 12,
        });
}
