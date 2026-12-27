using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Classification.Neighbors;
using AiDotNet.Interfaces;
using AiDotNet.Classification.Meta;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class StackingClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.ensemble.StackingClassifier(estimators=[('gnb', sklearn.naive_bayes.GaussianNB(var_smoothing=1e-09))], final_estimator=sklearn.neighbors.KNeighborsClassifier(n_neighbors=5), cv=5, stack_method='predict_proba')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new StackingClassifier<double>(
            new IClassifier<double>[] { new GaussianNaiveBayes<double>() },
            () => new KNeighborsClassifier<double>());

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new StackingClassifier<double>();

    protected override bool HasFlatParameters => false;
}
