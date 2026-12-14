using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class InterventionAnalysisModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new InterventionAnalysisModel<double>();

    public override string? Reference => "statsmodels.tsa.statespace.sarimax.SARIMAX(order=(1,0,0), trend='c', exog=step(1899))";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new InterventionAnalysisModel<double>(new InterventionAnalysisOptions<double, Matrix<double>, Vector<double>>
        {
            AROrder = 1, MAOrder = 0, Trend = AiDotNet.Enums.AutoRegressiveTrend.Constant,
            Interventions = new List<AiDotNet.Models.InterventionInfo>
            {
                new() { StartIndex = reference.Int("intervention_start"), Duration = 0 },
            },
        });
}
