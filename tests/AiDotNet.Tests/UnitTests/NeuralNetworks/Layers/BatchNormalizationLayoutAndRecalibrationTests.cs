using System;
using System.Linq;
using AiDotNet.NeuralNetworks.Layers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

/// <summary>
/// Review regressions for #2272's BatchNorm changes: a declared ChannelsLast layout must beat the NCHW heuristic, and a
/// recalibration pass must use batch statistics even when the layer is in evaluation mode.
/// </summary>
public class BatchNormalizationLayoutAndRecalibrationTests
{
    private static Tensor<double> Ramp(params int[] shape)
    {
        var tensor = new Tensor<double>(shape);
        for (int i = 0; i < tensor.Length; i++)
            tensor[i] = ((i * 37) % 23) * 0.5 + (i % 4) * 3.0;
        return tensor;
    }

    [Fact]
    public void DeclaredChannelsLast_NormalizesTheTrailingAxis_EvenWhenAxisOneAlsoMatches()
    {
        // [2, 4, 3, 4]: axis 1 AND the trailing axis both equal the 4 features. Declared ChannelsLast, the features are
        // the trailing axis, so each trailing index must come out with zero mean over the other 24 values.
        var layer = new BatchNormalizationLayer<double>(4) { Layout = BatchNormDataLayout.ChannelsLast };
        layer.SetTrainingMode(true);
        var input = Ramp(2, 4, 3, 4);
        var output = layer.Forward(input);

        Assert.Equal(input.Shape.ToArray(), output.Shape.ToArray());
        for (int feature = 0; feature < 4; feature++)
        {
            double sum = 0;
            int count = 0;
            for (int i = feature; i < output.Length; i += 4) { sum += output[i]; count++; }
            Assert.True(Math.Abs(sum / count) < 1e-9,
                $"Trailing feature {feature} has mean {sum / count} after normalization; the layer normalized axis 1.");
        }
    }

    [Fact]
    public void Recalibration_UsesBatchStatistics_WhenTheLayerIsInEvaluationMode()
    {
        // A PredictCore that forces evaluation mode must not turn a recalibration pass into plain inference: with the
        // overwrite flag set, an eval-mode forward still replaces the running statistics with the batch's own.
        var layer = new BatchNormalizationLayer<double>(4);
        layer.SetTrainingMode(false);
        var input = Ramp(3, 4, 5, 5);
        layer.OverwriteRunningStatistics = true;
        try { layer.Forward(input); }
        finally { layer.OverwriteRunningStatistics = false; }

        var runningMean = layer.GetRunningMean();
        for (int channel = 0; channel < 4; channel++)
        {
            double sum = 0;
            int count = 0;
            for (int b = 0; b < 3; b++)
                for (int p = 0; p < 25; p++) { sum += input[(b * 4 + channel) * 25 + p]; count++; }
            Assert.Equal(sum / count, runningMean[channel], 9);
        }
    }

    [Fact]
    public void Recalibration_MakesTheEvaluationForwardReproduceTheTrainingForward()
    {
        // The recalibrated statistics are the batch's own, biased variance included, so the eval-mode function on that
        // batch is the one training optimized. Storing the unbiased m/(m-1) estimate here (as the momentum update does)
        // perturbed every normalized feature by sqrt(m/(m-1)) and failed Non-Attentive Tacotron's training probes.
        var layer = new BatchNormalizationLayer<double>(4);
        var input = Ramp(1, 4, 2, 2);                       // four values per feature: the correction would be 4/3
        layer.SetTrainingMode(true);
        var training = layer.Forward(input);
        layer.SetTrainingMode(false);
        layer.OverwriteRunningStatistics = true;
        try { layer.Forward(input); }
        finally { layer.OverwriteRunningStatistics = false; }
        var evaluation = layer.Forward(input);
        for (int i = 0; i < training.Length; i++)
            Assert.Equal(training[i], evaluation[i], 9);
    }

    [Fact]
    public void Recalibration_LeavesAFrozenLayerAlone()
    {
        // Open-Vocabulary SAM trains against a frozen CLIP tower. Recalibrating the tower's statistics after training
        // judged the trained weights on features they had never seen: a loss of 13.3 instead of 1.6.
        var layer = new BatchNormalizationLayer<double>(4) { KeepsRunningStatistics = true };
        var input = Ramp(3, 4, 5, 5);
        layer.SetTrainingMode(false);
        var before = layer.Forward(input).ToArray();

        layer.SetTrainingMode(true);
        layer.OverwriteRunningStatistics = true;
        try { layer.Forward(input); }
        finally { layer.OverwriteRunningStatistics = false; }
        layer.Forward(input);

        layer.SetTrainingMode(false);
        Assert.Equal(before, layer.Forward(input).ToArray());
        Assert.All(layer.GetRunningMean().ToArray(), mean => Assert.Equal(0.0, mean));
    }

    [Fact]
    public void Deserialization_RebuildsASizedLayer_WithItsDeclaredLayout()
    {
        // The metadata once held only epsilon and momentum: the rebuilt layer was lazy and Infer. A model restoring
        // into its own sized ChannelsFirst layer then saw different construction state and replaced that layer, so a
        // model holding it directly (CAM++'s encoder) ran its pre-restore weights.
        var layer = new BatchNormalizationLayer<double>(4) { Layout = BatchNormDataLayout.ChannelsFirst };
        var metadata = layer.GetMetadata().ToDictionary(pair => pair.Key, pair => (object)pair.Value);
        var rebuilt = AiDotNet.Helpers.DeserializationHelper.CreateLayerFromType<double>(
            typeof(BatchNormalizationLayer<>).FullName ?? nameof(BatchNormalizationLayer<double>), new[] { -1 }, new[] { -1 }, metadata);

        var restored = Assert.IsType<BatchNormalizationLayer<double>>(rebuilt);
        Assert.Equal(BatchNormDataLayout.ChannelsFirst, restored.Layout);
        Assert.Equal(layer.ParameterCount, restored.ParameterCount);
    }
}
