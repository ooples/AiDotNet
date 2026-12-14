using AiDotNet.Finance.Volatility;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class HarRvModelTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new HarRvModel<double>();

    protected override string? Reference => "statsmodels.OLS(RV_(t+1) ~ RV_t + RV_week + RV_month) (Corsi 2009 HAR-RV)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new HarRvModel<double>(new RegressionOptions<double> { UseIntercept = true });
}
