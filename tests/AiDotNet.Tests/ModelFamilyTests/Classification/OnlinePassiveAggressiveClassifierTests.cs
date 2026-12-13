using AiDotNet.Interfaces;
using AiDotNet.OnlineLearning;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class OnlinePassiveAggressiveClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "river.multiclass.OneVsRestClassifier(river.linear_model.PAClassifier(C=1.0, mode=1))";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new OnlinePassiveAggressiveClassifier<double>();
}
