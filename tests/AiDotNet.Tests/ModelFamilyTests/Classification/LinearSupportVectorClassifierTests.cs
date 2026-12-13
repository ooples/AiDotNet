using AiDotNet.Interfaces;
using AiDotNet.Classification.SVM;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class LinearSupportVectorClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.svm.LinearSVC(C=1.0, loss='hinge', dual=True, max_iter=100000, tol=1e-06)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new LinearSupportVectorClassifier<double>();
}
