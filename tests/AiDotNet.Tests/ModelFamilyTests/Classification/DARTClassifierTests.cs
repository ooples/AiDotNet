using AiDotNet.Models.Options;
using AiDotNet.Interfaces;
using AiDotNet.Classification.Boosting;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class DARTClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "lightgbm.LGBMClassifier(boosting_type='dart', n_estimators=100, learning_rate=0.1, drop_rate=0.1, xgboost_dart_mode=True, max_depth=3, num_leaves=8, min_child_samples=1, verbose=-1)";

    // LightGBM's DART drops each tree with probability drop_rate scaled by its weight (uniform_drop=false), skips
    // dropout in half the rounds (skip_drop=0.5) and drops at most 50 trees (max_drop=50); AiDotNet's defaults
    // are the DART paper's: dropout in every round, at least one tree, no shrinkage.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new DARTClassifier<double>(new DARTClassifierOptions<double>
        {
            NumberOfIterations = 100,
            LearningRate = 0.1,
            DropoutRate = 0.1,
            DropoutType = DARTDropoutType.Weighted,
            SkipDropRate = 0.5,
            OneDrop = false,
            MaxDrop = 50,
            MaxDepth = 3,
            MinSamplesLeaf = 1,
            Seed = 0,
        });

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new DARTClassifier<double>();
}
