using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.NeuralNetworks;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// CSDI's denoiser was a chain of dense layers. The paper's network attends over time and over the features in every
/// residual block (Tashiro et al. 2021).
/// </summary>
[Collection("FusedTrainingSerial")]
public sealed class CsdiNetworkTests
{
    private const int Length = 8;

    private static CSDI<double> Model(int features) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: features, outputSize: Length),
        new CSDIOptions<double>
        {
            SequenceLength = Length, NumFeatures = features, HiddenDimension = 8, NumResidualLayers = 2, NumDiffusionSteps = 4,
            NumSamples = 3, NumHeads = 2, TimeEmbeddingDim = 8, FeatureEmbeddingDim = 4, DropoutRate = 0, Seed = 3,
        });

    private static Tensor<double> Waves(double phase, params int[] shape) => new(
        shape, new Vector<double>(Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(i => Math.Sin((0.7 * i) + phase)).ToArray()));

    [Theory]
    [Trait("category", "unit")]
    [InlineData(1, 2)]
    [InlineData(3, 4)]
    public void Every_residual_block_attends_over_time_and_over_several_features(int features, int attentions)
        => Assert.Equal(attentions, Model(features).Layers.OfType<MultiHeadAttentionLayer<double>>().Count());

    [Fact]
    [Trait("category", "unit")]
    public void The_noise_at_every_step_depends_on_every_observed_value_of_every_feature()
    {
        const int features = 2, history = 5, horizon = 4;
        var network = new CSDINetwork<double>(features, 8, 2, 2, 8, 4, 0);
        var noisy = Waves(0.3, 1, horizon);
        var step = Waves(1.1, 1, 16);
        double[] Predict(double[] observed) => network.PredictNoise(
            AiDotNetEngine.Current, noisy, new Tensor<double>(new[] { 1, features, history }, new Vector<double>(observed)), step).ToArray();

        double[] values = Waves(0, 1, features, history).ToArray();
        double[] before = Predict((double[])values.Clone());
        Assert.Equal(horizon, before.Length);
        for (int i = 0; i < values.Length; i++)
        {
            double[] changed = (double[])values.Clone();
            changed[i] += 1;
            double[] after = Predict(changed);
            for (int h = 0; h < horizon; h++)
                Assert.True(Math.Abs(before[h] - after[h]) > 1e-12, $"Observed value {i} does not reach forecast step {h}.");
        }
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(1)]
    [InlineData(2)]
    public void Every_layer_trains_a_batch_equals_its_rows_and_the_model_reopens(int features)
    {
        var model = Model(features);
        model.Predict(Waves(0, 1, Length, features));
        NetworkFaultChecks.AssertEveryLayerTrains(model, () =>
        {
            for (int step = 0; step < 3; step++) model.Train(Waves(0, 3, Length, features), Waves(2, 3, Length));
        });

        model.SetTrainingMode(false);
        NetworkFaultChecks.AssertBatchEqualsRows(model.Predict, Waves(0, 3, Length, features));
        NetworkFaultChecks.AssertReopensIdentically(model, Model(features), Waves(0, 2, Length, features));
    }
}
