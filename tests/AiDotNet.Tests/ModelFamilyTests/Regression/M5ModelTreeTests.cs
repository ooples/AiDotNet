using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Regression;

public class M5ModelTreeTests : RegressionModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new M5ModelTree<double>();

    protected override string? Reference => "M5 model tree (Quinlan 1992): SDR splits, min 4 cases per side, subtree-attribute linear models with greedy elimination, pruning, smoothing k=15; numpy";

    // PruningFactor = 0 is Quinlan's rule (prune when the node model is no worse than its subtree).
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(RegressionReference reference, int featureCount)
        => new M5ModelTree<double>(new M5ModelTreeOptions
        {
            MinInstancesPerLeaf = 4,
            PruningFactor = 0.0,
            SmoothingConstant = 15.0,
            UseLinearRegressionAtLeaves = true,
            UsePruning = true,
            MaxDepth = 30
        });
}
