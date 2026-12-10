using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class UnobservedComponentsModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        // The test series is a line plus a period-20 sine; without the seasonal a local linear trend follows the
        // sine's last slope, as it should.
        => new UnobservedComponentsModel<double, Matrix<double>, Vector<double>>(
            new UnobservedComponentsOptions<double, Matrix<double>, Vector<double>> { SeasonalPeriod = 20 });

    // The model's trend is always a local linear trend (level and slope), so it is checked against the fixture's
    // local linear trend with a 12-month seasonal, not the local level case.
    public override string? Reference => "statsmodels.tsa.statespace.structural.UnobservedComponents(level='local linear trend', seasonal=12)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new UnobservedComponentsModel<double, Matrix<double>, Vector<double>>(
            new UnobservedComponentsOptions<double, Matrix<double>, Vector<double>>
            {
                SeasonalPeriod = 12,
                IncludeCycle = false,
                OptimizeParameters = true,
            });

    protected override IReadOnlyDictionary<string, double> FittedParameters(IFullModel<double, Matrix<double>, Vector<double>> model)
    {
        return new Dictionary<string, double>
        {
            ["sigma2.irregular"] = MetadataValues(model, "IrregularVariance")[0],
            ["sigma2.level"] = MetadataValues(model, "LevelVariance")[0],
            ["sigma2.trend"] = MetadataValues(model, "TrendVariance")[0],
            ["sigma2.seasonal"] = MetadataValues(model, "SeasonalVariance")[0],
        };
    }
}
