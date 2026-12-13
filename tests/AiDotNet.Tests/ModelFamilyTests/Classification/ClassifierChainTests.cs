using AiDotNet.Classification.Neighbors;
using AiDotNet.Interfaces;
using AiDotNet.Classification.Meta;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class ClassifierChainTests : ClassificationModelTestBase
{
    protected override string Reference => "sklearn.multioutput.ClassifierChain(sklearn.neighbors.KNeighborsClassifier(n_neighbors=5), order=[0, 1, 2], chain_method='predict')";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new ClassifierChain<double>(() => new KNeighborsClassifier<double>());

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new ClassifierChain<double>();

    protected override bool HasFlatParameters => false;
}
