using AiDotNet.Interfaces;
using AiDotNet.Classification.SVM;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class NuSupportVectorClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.svm.NuSVC(nu=0.5, kernel='rbf', gamma='scale', tol=0.001)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        // The shared classification contract deliberately includes a 90/10 class-prior case.
        // For nu-SVC, feasibility requires nu <= 2 * minorityFraction, so use one explicit
        // paper-valid value for the entire model-family suite instead of silently changing a
        // caller's requested nu during training.
        => new NuSupportVectorClassifier<double>(new SVMOptions<double> { Probability = true, Seed = 1 }, nu: 0.1);

    // The reference was generated with nu = 0.5 (see Reference); comparing the suite's nu = 0.1 model against it
    // compares two different problems.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new NuSupportVectorClassifier<double>(new SVMOptions<double> { Probability = true, Seed = 1 }, nu: 0.5);
}
