using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.NeuralNetworks;

public class MobileNetV3NetworkTests : NeuralNetworkModelTestBase<float>
{
    // Per Howard et al. ICCV 2019: MobileNetV3-Large
    protected override int[] InputShape => [1, 3, 32, 32];
    protected override int[] OutputShape => [1000];

    // MoreData's default 50+200-iteration probe overruns the 120 s per-test gate on MobileNetV3-Large
    // (inverted-residual + SE + hard-swish, 1000-way head) even at 32x32 — the lighter 10-iteration
    // Training and 100-iteration memorization tests fit, only MoreData does not. Cap MoreData to a
    // smoke gap (10 vs 30 steps): still catches a training DIVERGENCE (long-run loss >> short-run
    // loss), with the relaxed absolute tolerance the generated heavy-model scaffolds use.
    protected override int MoreDataShortIterations => 10;
    protected override int MoreDataLongIterations => 30;
    protected override double MoreDataTolerance => 0.5;

    protected override INeuralNetworkModel<float> CreateNetwork()
    {
        var options = new MobileNetV3Options
        {
            Variant = MobileNetV3Variant.Large,
            NumClasses = 1000,
            InputHeight = 32,
            InputWidth = 32
        };
        // MSE loss matches test evaluation (CategoricalCrossEntropy derivative
        // assumes softmax-normalized probabilities, wrong for raw logits)
        // One picture gets 1/4096 of the published rate, too little for these invariants, so the fixture steps with Adam;
        // ImageClassifierReferenceTests holds the default recipe to the reference.
        return new MobileNetV3Network<float>(
            new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1000),
            optimizer: new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>()),
            lossFunction: new MeanSquaredErrorLoss<float>(), options: options);
    }
}
