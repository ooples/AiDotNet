using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>Checks shared by the regression tests of networks that left a part untrained or mixed up a batch.</summary>
internal static class NetworkFaultChecks
{
    /// <summary>Runs <paramref name="train"/> and fails for every layer with parameters none of which moved.</summary>
    /// <remarks>Lazily sized layers must have their parameters already: predict once before calling this.</remarks>
    internal static void AssertEveryLayerTrains(NeuralNetworkBase<double> model, Action train)
    {
        var before = model.Layers.Select(layer => layer.GetParameters().ToArray()).ToList();
        Assert.Contains(before, values => values.Length > 0);

        train();

        var untrained = new List<string>();
        for (int i = 0; i < before.Count; i++)
        {
            double[] after = model.Layers[i].GetParameters().ToArray();
            Assert.Equal(before[i].Length, after.Length);
            if (before[i].Length > 0 && before[i].SequenceEqual(after))
                untrained.Add($"{i} ({model.Layers[i].GetType().Name})");
        }

        Assert.True(untrained.Count == 0, $"Layers without any trained parameter: {string.Join(", ", untrained)}.");
    }

    /// <summary>Every row of a batch must get the answer it gets alone.</summary>
    internal static void AssertBatchEqualsRows(Func<Tensor<double>, Tensor<double>> predict, Tensor<double> batch, double tolerance = 1e-9)
    {
        int rows = batch.Shape[0];
        double[] values = batch.ToArray();
        int perRow = values.Length / rows;
        double[] together = predict(batch).ToArray();
        Assert.Equal(0, together.Length % rows);
        int perAnswer = together.Length / rows;
        var rowShape = batch.Shape.ToArray();
        rowShape[0] = 1;
        for (int r = 0; r < rows; r++)
        {
            var row = new Tensor<double>(rowShape, new Vector<double>(values.Skip(r * perRow).Take(perRow).ToArray()));
            AssertClose(predict(row).ToArray(), together.Skip(r * perAnswer).Take(perAnswer).ToArray(), tolerance, $"row {r}");
        }
    }

    /// <summary>A model loaded from the saved bytes must answer to the last bit as the saved one.</summary>
    internal static void AssertReopensIdentically(
        NeuralNetworkBase<double> trained, NeuralNetworkBase<double> fresh, Tensor<double> input)
    {
        trained.SetTrainingMode(false);
        double[] expected = trained.Predict(input).ToArray();
        fresh.Deserialize(trained.Serialize());
        fresh.SetTrainingMode(false);
        Assert.Equal(expected, fresh.Predict(input).ToArray());
    }

    /// <summary>An older file lacks the marker: rename it in the file, so the reader does not find it.</summary>
    internal static void AssertRefusesAFileWithout(string marker, NeuralNetworkBase<double> trained, NeuralNetworkBase<double> fresh)
    {
        byte[] saved = trained.Serialize();
        byte[] name = System.Text.Encoding.UTF8.GetBytes(marker);
        int at = Enumerable.Range(0, saved.Length - name.Length + 1)
            .Single(i => saved.AsSpan(i, name.Length).SequenceEqual(name));
        saved[at] = (byte)'x';
        double[] before = fresh.GetParameters().ToArray();

        var error = Assert.Throws<System.IO.InvalidDataException>(() => fresh.Deserialize(saved));

        Assert.Contains("Train the model again", error.Message);
        Assert.Equal(before, fresh.GetParameters().ToArray());
    }

    internal static void AssertClose(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what}, value {i}: expected {expected[i]:R}, got {actual[i]:R}.");
    }
}
