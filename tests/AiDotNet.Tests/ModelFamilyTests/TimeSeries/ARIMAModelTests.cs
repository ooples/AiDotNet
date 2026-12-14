using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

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

    [Fact(Timeout = 120000)]
    public async Task Metadata_coefficients_are_copies_that_cannot_change_the_forecast()
    {
        await Task.Yield();
        var series = new double[60];
        for (int t = 0; t < series.Length; t++) series[t] = 0.4 * t + Math.Sin(0.7 * t) + 0.3 * Math.Cos(1.9 * t);
        var y = new Vector<double>(series);
        var x = new Matrix<double>(series.Length, 1);
        for (int t = 0; t < series.Length; t++) x[t, 0] = t;
        var model = new ARIMAModel<double>(new ARIMAOptions<double>
        {
            P = 1, D = 1, Q = 1, AutoDetectSeasonality = false, FitIntercept = false,
        });
        model.Train(x, y);
        var before = model.Forecast(y, 5);

        var info = model.GetModelMetadata().AdditionalInfo;
        var ar = (Vector<double>)info["ARCoefficients"];
        var ma = (Vector<double>)info["MACoefficients"];
        double fittedAr = ar[0], fittedMa = ma[0];
        ar[0] = 0.99;
        ma[0] = -0.99;

        var after = model.Forecast(y, 5);
        for (int h = 0; h < 5; h++) Assert.Equal(before[h], after[h]);
        Assert.Equal(fittedAr, MetadataValues(model, "ARCoefficients")[0]);
        Assert.Equal(fittedMa, MetadataValues(model, "MACoefficients")[0]);
    }
}
