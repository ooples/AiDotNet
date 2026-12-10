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
            UseSeasonal = true,
            SeasonalPeriod = 20, // Match test data's seasonal period
            IncludeTrend = true
        });

    public override string? Reference => "statsmodels.tsa.holtwinters.ExponentialSmoothing(trend='add', seasonal='mul', seasonal_periods=12)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new ExponentialSmoothingModel<double>(new ExponentialSmoothingOptions<double>
        {
            UseTrend = true, UseSeasonal = true, SeasonalPeriod = 12,
            Seasonality = AiDotNet.Enums.SeasonalComponent.Multiplicative,
            // statsmodels minimises the one-step-ahead squared error; the model's default scores a season ahead.
            FitHorizon = 1,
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
