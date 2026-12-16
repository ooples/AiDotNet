using System.Threading.Tasks;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActiveLearning;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ActiveLearning;

/// <summary>
/// Issue #2937 (active learning part): BALD, BatchBALD and variation ratios must sample the model through Monte Carlo
/// dropout (Houlsby et al. 2011; Gal et al. 2017), not perturb a deterministic model's output logits. For a
/// deterministic model every pass is identical, so the mutual information and the variation ratio are 0.
/// </summary>
public class BayesianAcquisitionMcDropoutTests
{
    private static Tensor<double> Pool()
    {
        var pool = new Tensor<double>(new[] { 15, 4 });
        for (int i = 0; i < 15; i++)
        {
            for (int j = 0; j < 4; j++)
            {
                pool[i, j] = System.Math.Sin(0.9 * i + 1.3 * j) * (1 + 0.2 * j);
            }
        }

        return pool;
    }

    private static NeuralNetwork<double> Network(bool withDropout)
    {
        var layers = new List<ILayer<double>>
        {
            new DenseLayer<double>(16, activationFunction: new AiDotNet.ActivationFunctions.ReLUActivation<double>())
        };
        if (withDropout)
        {
            layers.Add(new DropoutLayer<double>(0.5));
        }

        layers.Add(new DenseLayer<double>(3, activationFunction: new AiDotNet.ActivationFunctions.IdentityActivation<double>()));
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: 4,
            outputSize: 3,
            layers: layers)
        {
            RandomSeed = 5,
        };
        return new NeuralNetwork<double>(architecture);
    }

    [Fact(Timeout = 120000)]
    public async Task DeterministicModel_HasZeroBaldAndVariationRatio()
    {
        await Task.Yield();
        var model = Network(withDropout: false);
        var pool = Pool();

        foreach (var scores in new[]
        {
            new BALD<double>(numMcSamples: 10).ComputeInformativenessScores(model, pool),
            new BatchBALD<double>(numMcSamples: 10).ComputeInformativenessScores(model, pool),
            new VariationRatios<double>().ComputeInformativenessScores(model, pool),
        })
        {
            Assert.Equal(15, scores.Length);
            Assert.All(scores.ToArray(), s => Assert.Equal(0.0, s, 12));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task DropoutModel_ProducesPositiveMutualInformation()
    {
        await Task.Yield();
        var model = Network(withDropout: true);
        var pool = Pool();

        var bald = new BALD<double>(numMcSamples: 30).ComputeInformativenessScores(model, pool).ToArray();
        Assert.All(bald, s => Assert.True(s >= -1e-12));
        Assert.True(bald.Max() > 1e-4, "MC dropout passes through the network's dropout layer must disagree");

        // Plain Predict stays deterministic after sampling (dropout is switched back off)
        var first = model.Predict(pool).ToArray();
        var second = model.Predict(pool).ToArray();
        Assert.Equal(first, second);
    }

    [Fact(Timeout = 60000)]
    public async Task DropoutInsideACompositeLayer_IsFound()
    {
        await Task.Yield();
        var block = new TransformerEncoderBlock<double>(hiddenSize: 8, numHeads: 2, ffnDim: 16, dropoutRate: 0.1);
        var found = new List<ILayer<double>>();
        McDropoutSampler.CollectDropoutLayers(block, found, new HashSet<ILayer<double>>());

        // the block's attention and feed-forward dropouts, and not the block itself (it holds layer norms)
        Assert.Equal(2, found.Count);
        Assert.All(found, layer => Assert.IsType<DropoutLayer<double>>(layer));
    }
}
