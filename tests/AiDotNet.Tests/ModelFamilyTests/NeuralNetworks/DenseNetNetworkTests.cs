using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.NeuralNetworks;

public class DenseNetNetworkTests : NeuralNetworkModelTestBase<float>
{
    // Per Huang et al. 2017: CIFAR-10 uses 32x32 input with 10 classes
    protected override int[] InputShape => [1, 3, 32, 32];
    protected override int[] OutputShape => [10];

    protected override INeuralNetworkModel<float> CreateNetwork()
    {
        // CIFAR variant per paper: 3 blocks, growth rate 12, small stem
        var config = new DenseNetConfiguration(
            variant: DenseNetVariant.Custom,
            numClasses: 10,
            inputHeight: 32,
            inputWidth: 32,
            inputChannels: 3,
            growthRate: 12,
            compressionFactor: 0.5,
            customBlockLayers: [4, 4, 4]); // 3 blocks per CIFAR paper

        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3,
            outputSize: 10);

        return new DenseNetNetwork<float>(arch, config,
            // These invariants train for hundreds of steps on one sample and a squared error, which the paper's rate of 0.1
            // is not meant for. DenseNetPaperTests checks the default recipe.
            optimizer: new AiDotNet.Optimizers.AdamOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new AiDotNet.Models.Options.AdamOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = 1e-4, UseAMSGrad = true }),
            lossFunction: new AiDotNet.LossFunctions.MeanSquaredErrorLoss<float>(),
            options: new AiDotNet.NeuralNetworks.Options.DenseNetOptions { SmallImageStem = true });
    }
}
