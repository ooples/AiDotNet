using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Classification.Online;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class HoeffdingTreeClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "river.tree.HoeffdingTreeClassifier(grace_period=50, delta=0.01, tau=0.05, max_depth=20, leaf_prediction='mc')";

    // The streaming VFDT (PartialFit) is the algorithm the reference implements: river's HoeffdingTreeClassifier with
    // majority-class leaves, fed the training split 20 times in order.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new HoeffdingTreeClassifier<double>(new HoeffdingTreeOptions<double>
        {
            GracePeriod = 50,
            Delta = 0.01,
            TieThreshold = 0.05,
            MaxDepth = 20,
        });

    protected override void TrainOnReferenceSplit(IFullModel<double, Matrix<double>, Vector<double>> model, Matrix<double> x, Vector<double> y)
    {
        var tree = (HoeffdingTreeClassifier<double>)model;
        for (int epoch = 0; epoch < 20; epoch++) tree.PartialFit(x, y);
    }

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new HoeffdingTreeClassifier<double>();

    protected override bool HasFlatParameters => false;
}
