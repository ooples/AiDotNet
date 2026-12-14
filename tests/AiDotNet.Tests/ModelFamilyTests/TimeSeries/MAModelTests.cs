using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class MAModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new MAModel<double>();

    // MA is a stationary model — it cannot capture trends by design
    protected override bool CanCaptureTrend => false;

    public override string? Reference => "statsmodels.tsa.arima.model.ARIMA(order=(0,0,1), trend='c')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new MAModel<double>(new MAModelOptions<double>
        {
            // statsmodels fits a constant level; the model's default lets the data choose a trend too.
            MAOrder = 1, Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant,
        });

    protected override IReadOnlyDictionary<string, double> FittedParameters(IFullModel<double, Matrix<double>, Vector<double>> model)
    {
        return new Dictionary<string, double> { ["ma.L1"] = MetadataValues(model, "MACoefficients")[0] };
    }
}
