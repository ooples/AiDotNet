using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class ARIMAXModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ARIMAXModel<double>();

    public override string? Reference => "statsmodels.tsa.statespace.sarimax.SARIMAX(exog, order=(1,0,0), trend='c')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new ARIMAXModel<double>(new ARIMAXModelOptions<double>
        {
            AROrder = 1, MAOrder = 0, DifferenceOrder = 0, ExogenousVariables = 1,
        });
}
