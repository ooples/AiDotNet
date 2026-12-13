using AiDotNet.Interfaces;
using AiDotNet.OnlineLearning;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class OnlineSGDClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "river.multiclass.OneVsRestClassifier(river.linear_model.LogisticRegression(optimizer=river.optim.SGD(0.01), l2=0.0001))";

    // river's LogisticRegression(SGD(0.01), l2=1e-4): a constant rate (AiDotNet's default decays it).
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new OnlineSGDClassifier<double>(0.01, LearningRateSchedule.Constant, l1Penalty: 0.0, l2Penalty: 0.0001, fitIntercept: true);

    protected override Matrix<double>? PredictReferenceProbabilities(IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x)
        => PerRow(x, row => ((OnlineSGDClassifier<double>)model).PredictClassProbabilities(row));

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new OnlineSGDClassifier<double>();
}
