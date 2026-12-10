using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class ARMAModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ARMAModel<double>();

    public override string? Reference => "statsmodels.tsa.arima.model.ARIMA(order=(1,0,1), trend='c')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new ARMAModel<double>(new ARMAOptions<double>
        {
            // statsmodels fits a constant level; the model's default lets the data choose a trend too.
            AROrder = 1, MAOrder = 1, Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant,
        });

    protected override IReadOnlyDictionary<string, double> FittedParameters(IFullModel<double, Matrix<double>, Vector<double>> model)
    {
        return new Dictionary<string, double>
        {
            ["ar.L1"] = MetadataValues(model, "ARCoefficients")[0], ["ma.L1"] = MetadataValues(model, "MACoefficients")[0],
        };
    }
}
