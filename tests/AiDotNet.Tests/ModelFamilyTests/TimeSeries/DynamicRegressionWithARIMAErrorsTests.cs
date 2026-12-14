using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class DynamicRegressionWithARIMAErrorsTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new DynamicRegressionWithARIMAErrors<double>();

    public override string? Reference => "statsmodels.tsa.statespace.sarimax.SARIMAX(exog, order=(1,0,0), trend='c')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new DynamicRegressionWithARIMAErrors<double>(new DynamicRegressionWithARIMAErrorsOptions<double>
        {
            ExternalRegressors = 1, AROrder = 1, MAOrder = 0, DifferenceOrder = 0,
        });
}
