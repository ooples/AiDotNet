using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class TransferFunctionModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new TransferFunctionModel<double>();

    public override string? Reference => "statsmodels.tsa.statespace.sarimax.SARIMAX(exog=[x(t), x(t-1)], order=(1,0,0), trend='c')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new TransferFunctionModel<double>(new TransferFunctionOptions<double, Matrix<double>, Vector<double>>
        {
            // A distributed lag of the input (lags 0 and 1) with AR(1) noise: the rational part delta(B) is off,
            // since statsmodels has no transfer-function denominator to compare it with.
            AROrder = 1, MAOrder = 0, InputLagOrder = 1, OutputLagOrder = 0, Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant,
        });
}
