using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>A network built from its file has the optional parts it was saved with, or loading says which one is missing.</summary>
public class SavedNetworkPartsTests
{
    private static readonly Vector<double> Predicted = new(new[] { 0.0, 2.0 }), Actual = new(new[] { 0.1, 0.0 });

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1);

    private static FeedForwardNeuralNetwork<double> Rebuild(FeedForwardNeuralNetwork<double> network)
    {
        using var file = new MemoryStream(network.Serialize(), writable: false);
        return Assert.IsType<FeedForwardNeuralNetwork<double>>(ModelTypeRegistry.CreateInstance<double>(network.GetType(), file));
    }

    [Theory]
    [InlineData(0.3)]
    [InlineData(1.7)]
    public void ALossWithItsOwnSetting_ComesBackWithIt(double delta)
    {
        using var network = new FeedForwardNeuralNetwork<double>(Architecture(), lossFunction: new HuberLoss<double>(delta));
        using var rebuilt = Rebuild(network);
        Assert.IsType<HuberLoss<double>>(rebuilt.DefaultLossFunction);
        Assert.Equal(network.DefaultLossFunction.CalculateLoss(Predicted, Actual), rebuilt.DefaultLossFunction.CalculateLoss(Predicted, Actual), 12);
    }

    [Fact]
    public void ALossAFileCannotHold_IsNamed()
    {
        using var network = new FeedForwardNeuralNetwork<double>(Architecture(), lossFunction: new WeightedLoss(_ => 2));
        var error = Assert.Throws<InvalidOperationException>(() => Rebuild(network));
        Assert.Contains("lossFunction", error.Message, StringComparison.Ordinal);
        Assert.Contains("which a file cannot hold", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TheDefaultLoss_IsLeftToTheConstructor()
    {
        using var network = new FeedForwardNeuralNetwork<double>(Architecture());
        using var rebuilt = Rebuild(network);
        Assert.IsType(network.DefaultLossFunction.GetType(), rebuilt.DefaultLossFunction);
    }

    [Fact(Timeout = 120000)]
    public async Task AResultFileOfAnEarlierRelease_StillLoads()
    {
        var x = new Tensor<double>(new[] { 12, 3 }, new Vector<double>(Enumerable.Range(0, 36).Select(i => Math.Sin(0.7 * i)).ToArray()));
        var y = new Tensor<double>(new[] { 12, 1 }, new Vector<double>(Enumerable.Range(0, 12).Select(i => i % 2 * 1.0).ToArray()));
        using var network = new FeedForwardNeuralNetwork<double>(Architecture());
        using var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(x, y))
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-2, MaxIterations = 3, BatchSize = 4 }))
            .BuildAsync();
        var type = result.Model!.GetType();
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".aimodel");
        try
        {
            result.SaveModel(path);
            // Earlier releases described the network itself where its type is named now.
            var file = JObject.Parse(System.Text.Encoding.UTF8.GetString(CompressionHelper.DecompressIfNeeded(File.ReadAllBytes(path))));
            var best = Assert.IsType<JObject>(file.SelectToken("OptimizationResult.BestSolution"));
            Assert.Contains("SavedNetworkReference", best["$type"]?.ToString() ?? string.Empty, StringComparison.Ordinal);
            best.Replace(new JObject { ["$type"] = $"{type.FullName}, {type.Assembly.GetName().Name}", ["SupportsTraining"] = true });
            File.WriteAllText(path, file.ToString());

            using var loaded = AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(
                path, _ => new FeedForwardNeuralNetwork<double>(Architecture()));
            var expected = result.Predict(x);
            var actual = loaded.Predict(x);
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected.GetFlat(i), actual.GetFlat(i), 10);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private sealed class WeightedLoss : LossFunctionBase<double>
    {
        private readonly Func<int, double> _weight;

        public WeightedLoss(Func<int, double> weight) => _weight = weight;

        public override double CalculateLoss(Vector<double> predicted, Vector<double> actual)
        {
            double sum = 0;
            for (int i = 0; i < predicted.Length; i++) sum += _weight(i) * Math.Abs(predicted[i] - actual[i]);
            return sum;
        }

        public override Tensor<double> ComputeTapeLoss(Tensor<double> predicted, Tensor<double> target) => predicted;
    }
}
