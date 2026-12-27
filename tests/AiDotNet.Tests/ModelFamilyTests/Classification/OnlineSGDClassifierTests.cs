using AiDotNet.Interfaces;
using AiDotNet.OnlineLearning;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class OnlineSGDClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "river.multiclass.OneVsRestClassifier(river.linear_model.LogisticRegression(optimizer=river.optim.SGD(0.01)))";

    protected override Matrix<double>? PredictReferenceProbabilities(IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x)
        => PerRow(x, row => ((OnlineSGDClassifier<double>)model).PredictClassProbabilities(row));

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new OnlineSGDClassifier<double>();
}
