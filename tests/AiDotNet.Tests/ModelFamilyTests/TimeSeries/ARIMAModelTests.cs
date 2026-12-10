using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class ARIMAModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ARIMAModel<double>();

    public override string? Reference => "statsmodels.tsa.arima.model.ARIMA(order=(1,1,1))";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new ARIMAModel<double>(new ARIMAOptions<double>
        {
            P = 1, D = 1, Q = 1, AutoDetectSeasonality = false, FitIntercept = false,
        });

    protected override IReadOnlyDictionary<string, double> FittedParameters(IFullModel<double, Matrix<double>, Vector<double>> model)
    {
        return new Dictionary<string, double>
        {
            ["ar.L1"] = MetadataValues(model, "ARCoefficients")[0], ["ma.L1"] = MetadataValues(model, "MACoefficients")[0],
        };
    }
}
