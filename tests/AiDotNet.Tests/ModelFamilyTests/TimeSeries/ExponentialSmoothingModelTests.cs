using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class ExponentialSmoothingModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ExponentialSmoothingModel<double>(new AiDotNet.Models.Options.ExponentialSmoothingOptions<double>
        {
            TrendComponent = AiDotNet.Enums.TrendComponent.Additive,
            Seasonality = AiDotNet.Enums.SeasonalComponent.Auto,
            SeasonalPeriod = 20, // Match test data's seasonal period
        });

    public override string? Reference => "statsmodels.tsa.holtwinters.ExponentialSmoothing(trend='add', seasonal='mul', seasonal_periods=12)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double>
        {
            TrendComponent = AiDotNet.Enums.TrendComponent.Additive, SeasonalPeriod = 12,
            Seasonality = AiDotNet.Enums.SeasonalComponent.Multiplicative,
        });

    protected override IReadOnlyDictionary<string, double> FittedParameters(IFullModel<double, Matrix<double>, Vector<double>> model)
    {
        return new Dictionary<string, double>
        {
            ["alpha"] = MetadataValues(model, "Alpha")[0], ["beta"] = MetadataValues(model, "Beta")[0],
            ["gamma"] = MetadataValues(model, "Gamma")[0],
        };
    }
}
