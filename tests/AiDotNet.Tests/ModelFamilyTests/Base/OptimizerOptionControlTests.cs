using System;
using System.Linq;
using AiDotNet.Audio.MusicAnalysis;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// The harness must see an option that acts through the optimizer, whether the fixture lets the model build its
/// optimizer or passes one in, and must still report an option that training doesn't read.
/// </summary>
public class OptimizerOptionControlTests
{
    private sealed class OwnOptimizer { }
    private sealed class SuppliedOptimizer { }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LearningRate_IsSeen_AndAnUnreadOptionIsNot(bool supplied)
    {
        const int notes = 2, binsPerOctave = 36, bins = notes * binsPerOctave / 12, outputWidth = 2 * notes + bins;
        BasicPitch<double> Create() => new(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: 8, outputSize: outputWidth) { RandomSeed = 11 },
            new BasicPitchOptions { NumHarmonicBins = bins, BinsPerOctave = binsPerOctave, NumMidiNotes = notes, EncoderFilters = 4, NumEncoderLayers = 1, DropoutRate = 0 },
            supplied ? new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null) : null);

        var input = new Tensor<double>(new[] { 4, 8 }, new Vector<double>(Enumerable.Range(0, 32).Select(i => Math.Sin(i)).ToArray()));
        var target = new Tensor<double>(new[] { 4, outputWidth },
            new Vector<double>(Enumerable.Range(0, 4 * outputWidth).Select(i => Math.Cos(i)).ToArray()));
        OptionSensitivityReport Measure(string option) => OptionSensitivityHarness.Measure(
            supplied ? typeof(SuppliedOptimizer) : typeof(OwnOptimizer), option,
            new OptionSensitivityProbe<BasicPitch<double>>(Create,
                model =>
                {
                    model.SetTrainingMode(false);
                    return OptionSensitivityHarness.Fingerprint(model.Predict(input).ToArray());
                },
                model =>
                {
                    model.SetTrainingMode(true);
                    model.Train(input, target);
                    model.Train(input, target);
                }));

        var rate = Measure(nameof(BasicPitchOptions.LearningRate));
        Assert.True(rate.Outcome == OptionSensitivityOutcome.Sensitive, rate.Detail);
        // The threshold acts only when notes are read off the output. The message shows that training was measured.
        var threshold = Measure(nameof(BasicPitchOptions.OnsetThreshold));
        Assert.Equal(OptionSensitivityOutcome.Insensitive, threshold.Outcome);
        Assert.Contains("after the fixed training steps", threshold.Detail);
    }
}
