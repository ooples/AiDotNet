using System;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// The positive control of the search that every neural network test runs: a network that saves its last batch must be
/// found, or a green result for the real networks proves nothing.
/// </summary>
public class SavedTrainingExamplesTests
{
    private static readonly double[] Measured =
        { 0.3127, -1.2043, 0.8871, 2.0419, -0.5566, 1.4312, 0.0983, -0.7725, 1.1009, 0.6654, -1.9031, 0.2218 };
    private static readonly double[] Tokens = { 17, 402, 3, 88, 951, 17, 260, 5, 733, 64, 12, 509 };

    [Fact]
    public void A_cached_four_value_tail_is_found()
    {
        byte[] tail = Measured.Skip(8).SelectMany(BitConverter.GetBytes).ToArray();
        Assert.Equal(SavedTrainingExamples.Finding.Found,
            SavedTrainingExamples.Search(tail, Tensor<double>(Measured, value => value)));
    }

    [Fact]
    public void A_cached_batch_is_found_in_double() => ControlFinds<double>(Measured, value => value);

    [Fact]
    public void A_cached_batch_is_found_in_float() => ControlFinds<float>(Measured, value => (float)value);

    [Fact]
    public void A_cached_batch_of_tokens_is_found()
    {
        ControlFinds<double>(Tokens, value => value);
        ControlFinds<float>(Tokens, value => (float)value);
    }

    [Theory]
    [InlineData(typeof(int))]
    [InlineData(typeof(long))]
    public void Tokens_stored_as_integers_are_found(Type stored)
    {
        byte[] file = new byte[3].Concat(Tokens.SelectMany(value =>
            stored == typeof(int) ? BitConverter.GetBytes((int)value) : BitConverter.GetBytes((long)value))).ToArray();

        Assert.Equal(SavedTrainingExamples.Finding.Found, SavedTrainingExamples.Search(file, Tensor(Tokens, value => value)));
    }

    [Fact]
    public void AShortCloneProbe_StillChecksTheTargetAndAllowsTheCloneComparison()
    {
        var input = Tensor(Measured.Take(3).ToArray(), value => value);
        var target = Tensor(Measured, value => value);
        void Check(byte[] bytes) => SavedTrainingExamples.Check("Clone", bytes, input, target,
            Array.Empty<Tensor<double>>(), reason: null, allowShortInput: true);

        Check(new byte[100]);
        var failure = Assert.ThrowsAny<Exception>(() => Check(Measured.SelectMany(BitConverter.GetBytes).ToArray()));
        Assert.Contains("training target", failure.Message);
    }

    [Fact]
    public void A_batch_that_was_cached_after_preprocessing_is_found()
    {
        var input = Tensor(Measured, value => value);
        using var network = new CachingNetwork<double>(input.Length, caches: true, preprocesses: true);
        network.Train(input, Target<double>());
        byte[] file = network.Serialize();

        Assert.Equal(SavedTrainingExamples.Finding.NotFound, SavedTrainingExamples.Search(file, input));
        var failure = Assert.ThrowsAny<Exception>(() => SavedTrainingExamples.Check("Control", file, input,
            Target<double>(), SavedTrainingExamples.Preprocessed(network, input), reason: null));
        Assert.Contains("preprocessed input", failure.Message);
    }

    [Theory]
    [InlineData(new double[] { 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5 })]
    [InlineData(new double[] { 0, 1, 2, 3, 4, 5, 6, 7 })]
    [InlineData(new double[] { 0.3127, -1.2043, 0.8871 })]
    public void An_input_that_allows_no_decision_fails_the_check(double[] values)
    {
        var failure = Assert.ThrowsAny<Exception>(() => SavedTrainingExamples.Check("Control", new byte[100],
            Tensor(values, value => value), Target<double>(), Array.Empty<Tensor<double>>(), reason: null));

        Assert.Contains("use a varied input", failure.Message);
    }

    private static void ControlFinds<T>(double[] values, Func<double, T> convert)
    {
        var input = Tensor(values, convert);
        using var caching = new CachingNetwork<T>(input.Length, caches: true, preprocesses: false);
        using var clean = new CachingNetwork<T>(input.Length, caches: false, preprocesses: false);
        caching.Train(input, Target<T>());
        clean.Train(input, Target<T>());
        byte[] withBatch = caching.Serialize();
        byte[] without = clean.Serialize();
        void Check(byte[] file, string? reason)
            => SavedTrainingExamples.Check("Control", file, input, Target<T>(), Array.Empty<Tensor<T>>(), reason);

        Assert.Contains("training input", Assert.ThrowsAny<Exception>(() => Check(withBatch, null)).Message);
        Check(withBatch, "a reason");
        Check(without, null);
        Assert.Contains("remove SavesTrainingExamplesBecause",
            Assert.ThrowsAny<Exception>(() => Check(without, "a reason")).Message);
    }

    private static Tensor<T> Tensor<T>(double[] values, Func<double, T> convert)
        => new(new[] { 1, values.Length }, new Vector<T>(values.Select(convert).ToArray()));

    // One output: too few values to search for, as for most real networks.
    private static Tensor<T> Target<T>() => new(new[] { 1, 1 });

    /// <summary>Saves its last training batch, the fault that the check looks for.</summary>
    private sealed class CachingNetwork<T> : NeuralNetwork<T>
    {
        private readonly bool _caches;
        private readonly bool _preprocesses;

        [Scratch] // declared below
        private Tensor<T>? _lastBatch;

        internal CachingNetwork(int inputs, bool caches, bool preprocesses)
            : base(new NeuralNetworkArchitecture<T>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: inputs, outputSize: 1))
        {
            _caches = caches;
            _preprocesses = preprocesses;
        }

        public override void Train(Tensor<T> input, Tensor<T> expectedOutput)
        {
            _lastBatch = _preprocesses ? PreprocessBatch(input) : input;
            base.Train(input, expectedOutput);
        }

        private Tensor<T> PreprocessBatch(Tensor<T> input)
            => new(input.Shape.ToArray(), new Vector<T>(input.ToVector().ToArray()
                .Select(value => (T)Convert.ChangeType((Convert.ToDouble(value) - 0.25) / 1.75, typeof(T))).ToArray()));

        protected override void RegisterState(ModelStateRegistry<T> state)
        {
            base.RegisterState(state);
            state.Declare("CachingNetwork._lastBatch", () => _caches ? _lastBatch : null, value => _lastBatch = value);
        }
    }
}
