using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class ARModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        // The family's series rise and repeat, which the default constant alone does not describe.
        => new ARModel<double>(new ARModelOptions<double>
        {
            Trend = AiDotNet.Enums.AutoRegressiveTrend.Auto, AutoDetectSeasonality = true,
        });

    public override string? Reference => "statsmodels.tsa.ar_model.AutoReg(lags=2, trend='c')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new ARModel<double>(new ARModelOptions<double>
        {
            AROrder = 2, Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant, AutoDetectSeasonality = false,
        });

    protected override IReadOnlyDictionary<string, double> FittedParameters(IFullModel<double, Matrix<double>, Vector<double>> model)
    {
        var phi = MetadataValues(model, "ARCoefficients");
        return new Dictionary<string, double> { ["ar.L1"] = phi[0], ["ar.L2"] = phi[1] };
    }
}
