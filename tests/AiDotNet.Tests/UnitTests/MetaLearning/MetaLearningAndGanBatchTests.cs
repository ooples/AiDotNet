using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.MetaLearning;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

public sealed class MetaLearningAndGanBatchTests
{
    private const int Seed = 42;

    [Theory]
    [InlineData("CAVIAAlgorithm")]
    [InlineData("DREAMAlgorithm")]
    [InlineData("GNNMetaAlgorithm")]
    [InlineData("HyperNetMetaRLAlgorithm")]
    [InlineData("iMAMLAlgorithm")]
    [InlineData("InContextRLAlgorithm")]
    [InlineData("MetaSGDAlgorithm")]
    [InlineData("PEARLAlgorithm")]
    [InlineData("ReptileAlgorithm")]
    [InlineData("SEALAlgorithm")]
    public void MetaLearningAlgorithms_AcceptClassIndexTargetsWithEmbeddingWidthOutputs(string algoName)
    {
        const int features = 6;
        const int caviaContext = 4;
        const int embedDim = 16;
        const int ways = 3;
        const int shots = 2;
        const int queries = 3;

        int modelInputSize = algoName == "CAVIAAlgorithm" ? features + caviaContext : features;
        var arch = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            inputSize: modelInputSize,
            outputSize: embedDim,
            layers: new List<ILayer<double>>
            {
                new DenseLayer<double>(24, (IActivationFunction<double>)new ReLUActivation<double>()),
                new DenseLayer<double>(embedDim, (IActivationFunction<double>)new IdentityActivation<double>())
            })
        { RandomSeed = Seed };

        var model = new FeedForwardNeuralNetwork<double>(arch);

        IMetaLearner<double, Tensor<double>, Tensor<double>> learner = algoName switch
        {
            "CAVIAAlgorithm" => new CAVIAAlgorithm<double, Tensor<double>, Tensor<double>>(new CAVIAOptions<double, Tensor<double>, Tensor<double>>(model) { ContextDimension = caviaContext, RandomSeed = Seed, AdaptationSteps = 1 }),
            "DREAMAlgorithm" => new DREAMAlgorithm<double, Tensor<double>, Tensor<double>>(new DREAMOptions<double, Tensor<double>, Tensor<double>>(model) { RandomSeed = Seed, AdaptationSteps = 1 }),
            "GNNMetaAlgorithm" => new GNNMetaAlgorithm<double, Tensor<double>, Tensor<double>>(new GNNMetaOptions<double, Tensor<double>, Tensor<double>>(model) { RandomSeed = Seed, AdaptationSteps = 1 }),
            "HyperNetMetaRLAlgorithm" => new HyperNetMetaRLAlgorithm<double, Tensor<double>, Tensor<double>>(new HyperNetMetaRLOptions<double, Tensor<double>, Tensor<double>>(model) { RandomSeed = Seed, AdaptationSteps = 1 }),
            "iMAMLAlgorithm" => new iMAMLAlgorithm<double, Tensor<double>, Tensor<double>>(new iMAMLOptions<double, Tensor<double>, Tensor<double>>(model) { RandomSeed = Seed, AdaptationSteps = 1 }),
            "InContextRLAlgorithm" => new InContextRLAlgorithm<double, Tensor<double>, Tensor<double>>(new InContextRLOptions<double, Tensor<double>, Tensor<double>>(model) { RandomSeed = Seed, AdaptationSteps = 1 }),
            "MetaSGDAlgorithm" => new MetaSGDAlgorithm<double, Tensor<double>, Tensor<double>>(new MetaSGDOptions<double, Tensor<double>, Tensor<double>>(model) { RandomSeed = Seed, AdaptationSteps = 1 }),
            "PEARLAlgorithm" => new PEARLAlgorithm<double, Tensor<double>, Tensor<double>>(new PEARLOptions<double, Tensor<double>, Tensor<double>>(model) { RandomSeed = Seed, AdaptationSteps = 1 }),
            "ReptileAlgorithm" => new ReptileAlgorithm<double, Tensor<double>, Tensor<double>>(new ReptileOptions<double, Tensor<double>, Tensor<double>>(model) { RandomSeed = Seed, AdaptationSteps = 1 }),
            "SEALAlgorithm" => new SEALAlgorithm<double, Tensor<double>, Tensor<double>>(new SEALOptions<double, Tensor<double>, Tensor<double>>(model) { RandomSeed = Seed, AdaptationSteps = 1 }),
            _ => throw new ArgumentOutOfRangeException(nameof(algoName))
        };

        var task = BuildFewShotTask(features, ways, shots, queries);
        var loss = learner.MetaTrain(new TaskBatch<double, Tensor<double>, Tensor<double>>(new IMetaLearningTask<double, Tensor<double>, Tensor<double>>[] { task }));
        Assert.True(!double.IsNaN(loss) && !double.IsInfinity(loss), $"{algoName} emitted non-finite meta loss: {loss}");

        var adapted = learner.Adapt(task);
        var pred = adapted.Predict(task.QueryInput);
        Assert.NotEmpty(pred.ToArray());
        Assert.All(pred.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v), $"{algoName} emitted non-finite adapted prediction."));
    }

    [Theory]
    [InlineData("ACGAN")]
    [InlineData("ConditionalGAN")]
    [InlineData("DCGAN")]
    [InlineData("InfoGAN")]
    [InlineData("ProgressiveGAN")]
    [InlineData("SAGAN")]
    [InlineData("WGAN")]
    public void GanModels_TrainPredictAndRoundTrip(string name)
    {
        const int side = 8;
        const int channels = 1;
        const int cols = channels * side * side;
        const int latent = 16;
        const int hidden = 32;
        IActivationFunction<double> relu = new ReLUActivation<double>();
        IActivationFunction<double> sigmoid = new SigmoidActivation<double>();

        NeuralNetworkArchitecture<double> ImageArch() =>
            new(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
                inputHeight: side, inputWidth: side, inputDepth: channels, outputSize: cols) { RandomSeed = Seed };

        NeuralNetworkArchitecture<double> GenArch() =>
            new(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: latent, outputSize: cols,
                layers: new List<ILayer<double>> { new DenseLayer<double>(hidden, relu), new DenseLayer<double>(cols, sigmoid) }) { RandomSeed = Seed };

        NeuralNetworkArchitecture<double> DiscArch(int output = 1) =>
            new(InputType.OneDimensional, NeuralNetworkTaskType.BinaryClassification,
                inputSize: cols, outputSize: output,
                layers: new List<ILayer<double>> { new DenseLayer<double>(hidden, relu), new DenseLayer<double>(output, sigmoid) }) { RandomSeed = Seed };

        NeuralNetworkBase<double> Build() => name switch
        {
            "ACGAN" => new ACGAN<double>(GenArch(), DiscArch(output: 3), 2, InputType.OneDimensional, options: new ACGANOptions { Seed = Seed }),
            "ConditionalGAN" => new ConditionalGAN<double>(GenArch(), DiscArch(), 2, InputType.OneDimensional, options: new ConditionalGANOptions { Seed = Seed }),
            "DCGAN" => new DCGAN<double>(new DCGANOptions { ImageChannels = channels, ImageHeight = side, ImageWidth = side, LatentSize = latent, Seed = Seed }),
            "InfoGAN" => new InfoGAN<double>(ImageArch(), new InfoGANOptions { LatentSize = latent, Seed = Seed }),
            "ProgressiveGAN" => new ProgressiveGAN<double>(new ProgressiveGANOptions { ImageChannels = channels, MaxResolutionLevel = 1, StartResolutionLevel = 1, LatentSize = latent, Seed = Seed }),
            "SAGAN" => new SAGAN<double>(ImageArch(), new SAGANOptions { LatentSize = latent, Seed = Seed }),
            "WGAN" => new WGAN<double>(GenArch(), DiscArch(), InputType.OneDimensional, new WGANOptions { Seed = Seed }),
            _ => throw new ArgumentOutOfRangeException(nameof(name))
        };

        bool isFlat = name is "ACGAN" or "ConditionalGAN" or "WGAN";
        int noiseCols = name is "ACGAN" or "ConditionalGAN" ? latent - 2 : latent;
        var noise = MakeFilledDoubleTensor(new[] { 4, noiseCols }, 0.1);
        var realBatch = isFlat
            ? MakeFilledDoubleTensor(new[] { 4, cols }, 0.3)
            : MakeFilledDoubleTensor(new[] { 4, channels, side, side }, 0.3);

        var model = Build();
        model.SetTrainingMode(true);
        model.Train(noise, realBatch);
        model.SetTrainingMode(false);

        var predNoise = name is "ACGAN" or "ConditionalGAN"
            ? MakeFilledDoubleTensor(new[] { 4, latent }, 0.1)
            : noise;
        var pred = model.Predict(predNoise);
        Assert.NotEmpty(pred.ToArray());
        Assert.All(pred.ToArray(), v => Assert.True(!double.IsNaN(v) && !double.IsInfinity(v), $"{name} emitted non-finite prediction."));

        var bytes = model.Serialize();
        Assert.NotEmpty(bytes);
        var restored = Build();
        restored.Deserialize(bytes);
        restored.SetTrainingMode(false);
        var pred2 = restored.Predict(predNoise);
        Assert.Equal(pred.Shape, pred2.Shape);
        Assert.Equal(
            model.GetParameters().ToArray(),
            restored.GetParameters().ToArray());
    }

    private static MetaLearningTask<double, Tensor<double>, Tensor<double>> BuildFewShotTask(int features, int ways, int shots, int queries)
    {
        var rng = new Random(Seed);
        int sRows = ways * shots;
        int qRows = ways * queries;
        var sX = new Tensor<double>(new[] { sRows, features });
        var sY = new Tensor<double>(new[] { sRows });
        var qX = new Tensor<double>(new[] { qRows, features });
        var qY = new Tensor<double>(new[] { qRows });

        int si = 0, qi = 0;
        for (int c = 0; c < ways; c++)
        {
            for (int k = 0; k < shots; k++)
            {
                for (int f = 0; f < features; f++) sX[si * features + f] = c * 0.5 + (rng.NextDouble() - 0.5) * 0.2;
                sY[si] = c;
                si++;
            }
            for (int k = 0; k < queries; k++)
            {
                for (int f = 0; f < features; f++) qX[qi * features + f] = c * 0.5 + (rng.NextDouble() - 0.5) * 0.2;
                qY[qi] = c;
                qi++;
            }
        }

        return new MetaLearningTask<double, Tensor<double>, Tensor<double>>
        {
            SupportSetX = sX,
            SupportSetY = sY,
            QuerySetX = qX,
            QuerySetY = qY,
            NumWays = ways,
            NumShots = shots,
            NumQueryPerClass = queries
        };
    }

    private static Tensor<double> MakeFilledDoubleTensor(int[] shape, double baseVal)
    {
        var t = new Tensor<double>(shape);
        var span = t.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = baseVal + (i % 7) * 0.01;
        return t;
    }
}
