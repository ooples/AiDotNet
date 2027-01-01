using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Document.Options;
using AiDotNet.Document.PixelToSequence;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Document;

public sealed class DocumentFlattenFacadeTests
{
    private const int Side = 16, Positions = Side * Side / 4, Features = 3 * Positions;

    private static AiModelBuilder<double, Tensor<double>, Tensor<double>> Builder(bool matcha, int[]? savedGrid = null)
    {
        var pool = new MaxPoolingLayer<double>(2, 2);
        var flatten = new FlattenLayer<double>();
        if (savedGrid is not null)
        {
            // Reproduce the published input shapes of a document classifier fitted
            // before explicit Flatten took ownership of the CNN layout.
            pool.ResolveFromShape(new[] { 1, 3, Side, Side });
            flatten.ResolveFromShape(new[] { 1, savedGrid[0], savedGrid[1] });
        }

        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.ThreeDimensional, NeuralNetworkTaskType.ImageClassification,
            inputHeight: Side, inputWidth: Side, inputDepth: 3, outputSize: 2,
            layers: new List<ILayer<double>> { pool, flatten, new DenseLayer<double>(2) }) { RandomSeed = 401 };
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        builder.ConfigureCompilation(CompilationOptions.Eager);
        builder.ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu });
        var loss = new CrossEntropyWithLogitsLoss<double>();
        if (matcha)
            builder.ConfigureModel(new MATCHA<double>(architecture,
                options: new MATCHAOptions { ImageSize = Side, MaxPatchesPerImage = 1 }, lossFunction: loss));
        else
            builder.ConfigureModel(new Pix2Struct<double>(architecture,
                options: new Pix2StructOptions { ImageSize = Side, PatchSize = Side, MaxPatches = 1 }, lossFunction: loss));
        return builder;
    }

    private static Tensor<double> Page(int index)
    {
        // Each 2x2 tile is constant. Exactly half the page is zero. Spatial
        // and channel order therefore give different, independently known inputs.
        var image = new Tensor<double>(new[] { 3, Side, Side });
        for (int c = 0; c < 3; ++c)
        for (int y = 0; y < Side; ++y)
        for (int x = 0; x < Side; ++x)
            image[c, y, x] = (c + x / 2 + y / 2 + index) % 2;
        return image;
    }

    private static void Verify(AiModelResult<double, Tensor<double>, Tensor<double>> result, bool tokenOrder)
    {
        var page = Page(0).Reshape(new[] { 1, 3, Side, Side });
        double[] parameters = result.GetParameters().ToArray();
        double[] logits = result.Predict(page).ToArray();
        Assert.Equal(2 * (Features + 1), parameters.Length);
        Assert.Equal(2, logits.Length);
        // The page standardizer uses the sample standard deviation. Pooling
        // returns the same normalized value per constant tile.
        double magnitude = Math.Sqrt((page.Length - 1.0) / page.Length);
        for (int k = 0; k < 2; ++k)
        {
            double expected = parameters[Features * 2 + k];
            for (int c = 0; c < 3; ++c)
            for (int p = 0; p < Positions; ++p)
            {
                int feature = tokenOrder ? p * 3 + c : c * Positions + p;
                bool positive = (c + p % (Side / 2) + p / (Side / 2)) % 2 == 1;
                expected += (positive ? magnitude : -magnitude) * parameters[feature * 2 + k];
            }
            Assert.Equal(expected, logits[k], 10);
        }

        using (var clone = Assert.IsType<AiModelResult<double, Tensor<double>, Tensor<double>>>(result.Clone()))
        {
            Assert.Equal(parameters, clone.GetParameters().ToArray());
            Assert.Equal(logits, clone.Predict(page).ToArray());
        }
        Assert.Equal(logits, result.Predict(page).ToArray());
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task TrainedClassifierUsesTheSameChannelOrderForPredictionAndClone(bool matcha)
    {
        var builder = Builder(matcha);
        builder.ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            { InitialLearningRate = 0.001, MaxIterations = 1, BatchSize = 2, Seed = 401 }));
        builder.ConfigureDataLoader(new StreamingDataLoader<double, Tensor<double>, Tensor<double>>(2,
            (i, _) => Task.FromResult((Page(i), new Tensor<double>(new[] { 2 },
                new Vector<double>(new[] { 1.0 - i, (double)i })))), batchSize: 2, numWorkers: 1),
            new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>> { Seed = 401, MaxSteps = 1 });
        using var result = await builder.BuildAsync();
        Verify(result, tokenOrder: false);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PreservesPreviouslyFittedTokenOrder(bool matcha)
    {
        using var result = Builder(matcha, new[] { Positions, 3 }).BuildForInference();
        Verify(result, tokenOrder: true);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void RejectsWrongChannelCountEvenWhenFeatureCountMatches(bool matcha)
    {
        var error = Assert.Throws<ArgumentException>(() => Builder(matcha, new[] { 32, 6 }));
        Assert.Contains("not compatible", error.Message);
    }
}
