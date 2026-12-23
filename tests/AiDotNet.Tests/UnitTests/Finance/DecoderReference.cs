using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>Loads the fixtures of tools/reference-data's forecaster generators into the models under test.</summary>
internal static class DecoderReference
{
    public static JsonElement Fixture(string name)
        => JsonDocument.Parse(File.ReadAllText(PathOf(name))).RootElement;

    public static string PathOf(string name)
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "UnitTests", "Finance", "ReferenceData", name);
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, relative))) directory = directory.Parent;
        return Path.Combine(directory?.FullName ?? throw new FileNotFoundException(relative), relative);
    }

    /// <summary>The parameters equal the generator's float64 weights to the precision of a float32 checkpoint.</summary>
    public static void AssertLoaded(IEnumerable<ILayer<double>> layers, JsonElement weights)
    {
        var parameters = layers.SelectMany(Parameters).ToArray();
        var expected = weights.EnumerateArray().Select(Values).ToArray();
        Assert.Equal(expected.Length, parameters.Length);
        for (int p = 0; p < expected.Length; p++)
        {
            Assert.Equal(expected[p].Length, parameters[p].Length);
            for (int i = 0; i < expected[p].Length; i++)
                Assert.True(Math.Abs(expected[p][i] - parameters[p][i]) <= 1e-7 * Math.Max(1.0, Math.Abs(expected[p][i])),
                    $"parameter {p}, value {i}: {parameters[p][i]:R}, the checkpoint holds {expected[p][i]:R}");
        }
    }

    public static double[] Values(JsonElement array) => array.EnumerateArray().Select(value => value.GetDouble()).ToArray();

    public static Tensor<double> Tensor(JsonElement array, params int[] shape) => Tensor(Values(array), shape);

    public static Tensor<double> Tensor(double[] values, params int[] shape) => new(shape, new Vector<double>(values));

    /// <summary>A layer's parameters in the order the generators write them.</summary>
    public static IEnumerable<Tensor<double>> Parameters(ILayer<double> layer) => layer switch
    {
        SundialPatchEmbeddingLayer<double> embedding => embedding.ReferenceParameters(),
        SundialFlowNetworkLayer<double> network => network.ReferenceParameters(),
        RotaryDecoderBlockLayer<double> block => block.ReferenceParameters(),
        DecoderNormLayer<double> norm => norm.ReferenceParameters(),
        DecoderProjectionLayer<double> projection => projection.ReferenceParameters(),
        KronosTokenizerLayer<double> tokenizer => tokenizer.ReferenceParameters(),
        KronosTokenEmbeddingLayer<double> embedding => embedding.ReferenceParameters(),
        KronosOutputLayer<double> output => output.ReferenceParameters(),
        _ => throw new ArgumentException($"No reference order for {layer.GetType().Name}.", nameof(layer)),
    };

    public static void Load(IEnumerable<ILayer<double>> layers, JsonElement weights)
    {
        var parameters = layers.SelectMany(Parameters).ToArray();
        Assert.Equal(weights.GetArrayLength(), parameters.Length);
        int index = 0;
        foreach (var values in weights.EnumerateArray()) Set(parameters[index++], Values(values));
    }

    public static void Set(Tensor<double> parameter, double[] values)
    {
        Assert.Equal(values.Length, parameter.Length);
        for (int i = 0; i < values.Length; i++) parameter[i] = values[i];
        AiDotNetEngine.Current.InvalidatePersistentTensor(parameter);
    }

    /// <summary>The loss, and the loss after one plain gradient step on the layers' parameters.</summary>
    public static (double Before, double After) SgdStep(IEnumerable<ILayer<double>> layers, Func<Tensor<double>> loss, double rate)
    {
        IReadOnlyList<Tensor<double>> parameters = TapeTrainingStep<double>.CollectParameters(layers.ToList());
        double before;
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        using (var tape = new GradientTape<double>())
        {
            var value = loss();
            gradients = tape.ComputeGradients(value, sources: parameters);
            before = value[0];
        }

        foreach (var parameter in parameters)
        {
            if (!gradients.TryGetValue(parameter, out var gradient)) continue;
            for (int i = 0; i < parameter.Length; i++) parameter[i] -= rate * gradient[i];
            AiDotNetEngine.Current.InvalidatePersistentTensor(parameter);
        }

        using var noGrad = new NoGradScope<double>();
        return (before, loss()[0]);
    }

    /// <summary>Equal to a relative 1e-9: both sides compute in float64.</summary>
    public static void Close(double[] expected, double[] actual, string what)
    {
        Assert.True(expected.Length == actual.Length, $"{what}: {expected.Length} values expected, {actual.Length} computed");
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-9 * Math.Max(1.0, Math.Abs(expected[i])),
                $"{what}[{i}]: {actual[i]:R}, the reference gives {expected[i]:R}");
    }

    public static void Close(JsonElement expected, Tensor<double> actual, string what) => Close(Values(expected), actual.ToArray(), what);

    public static void Close(JsonElement expected, double actual, string what)
        => Close(new[] { expected.GetDouble() }, new[] { actual }, what);

    /// <summary>The payload of a model saved before the named state existed: the entry carries another name.</summary>
    public static byte[] WithoutState(byte[] payload, string state)
    {
        var copy = (byte[])payload.Clone();
        var name = System.Text.Encoding.UTF8.GetBytes(state);
        int found = 0;
        for (int i = 0; i + name.Length <= copy.Length; i++)
        {
            int matched = 0;
            while (matched < name.Length && copy[i + matched] == name[matched]) matched++;
            if (matched < name.Length) continue;
            copy[i + name.Length - 1] = (byte)'#';
            found++;
        }

        Assert.True(found > 0, $"the payload does not name {state}");
        return copy;
    }

    public static double Normal(Random random)
        => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
}
