using AiDotNet.Interfaces;
using AiDotNet.Classification.SVM;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class SupportVectorClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.svm.SVC(C=1.0, kernel='rbf', gamma='scale', tol=0.001)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SupportVectorClassifier<double>(new SVMOptions<double> { Probability = true, Seed = 1 });
}
