using AiDotNet.Interfaces;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tests.IntegrationTests.TimeSeries;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class ProphetModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ProphetModel<double, Matrix<double>, Vector<double>>();

    public override ExternalReference? ExternalReferenceCheck => new(
        "prophet 1.6.0 at the maximum of its Stan model's posterior density (scripts/reference-fixtures/prophet_forecasts.py)",
        typeof(ProphetReferenceTests));
}
