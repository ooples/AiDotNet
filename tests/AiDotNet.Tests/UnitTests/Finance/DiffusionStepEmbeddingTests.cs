using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// CSDI and MGTSD told their denoiser the noise level as sin(2 pi t / (T - 1)), which is 0 at the first, the middle and
/// the last step, so almost clean and pure-noise values looked alike.
/// </summary>
[Collection("FusedTrainingSerial")]
public sealed class DiffusionStepEmbeddingTests
{
    private const int Length = 8;

    private static CSDI<double> Csdi(int steps, int length = Length) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: 1, outputSize: length),
        new CSDIOptions<double>
        {
            SequenceLength = length, HiddenDimension = 8, NumResidualLayers = 1, NumDiffusionSteps = steps, NumSamples = 1,
            NumHeads = 2, TimeEmbeddingDim = 8, FeatureEmbeddingDim = 4, DropoutRate = 0, Seed = 3,
        });

    private static MGTSD<double> Mgtsd(int steps, ILossFunction<double>? loss = null) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Simple, inputSize: Length, outputSize: Length) { RandomSeed = 5 },
        new MGTSDOptions<double>
        {
            ContextLength = Length, ForecastHorizon = Length, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
            DiffusionSteps = steps, DropoutRate = 0, NumGranularities = 2, GuidanceWeight = 0.5, Seed = 3,
        }, lossFunction: loss);

    private static Tensor<double> Waves(int rows, params int[] trailing) => new(
        new[] { rows, Length }.Concat(trailing).ToArray(),
        new Vector<double>(Enumerable.Range(0, rows * Length).Select(i => Math.Sin(0.7 * i)).ToArray()));

    private static void AssertFarApart(IReadOnlyList<double[]> rows)
    {
        Assert.Equal(3, rows.Count);
        for (int a = 0; a < rows.Count; a++)
            for (int b = a + 1; b < rows.Count; b++)
                Assert.True(rows[a].Zip(rows[b], (x, y) => Math.Abs(x - y)).Max() > 0.5, $"Steps {a} and {b} look alike.");
    }

    private static double[][] RowsOf(Tensor<double> table)
    {
        double[] values = table.ToArray();
        int width = values.Length / table.Shape[0];
        return Enumerable.Range(0, table.Shape[0]).Select(r => values.Skip(r * width).Take(width).ToArray()).ToArray();
    }

    [Fact]
    [Trait("category", "unit")]
    public void CsdiOneStepTrainingKeepsCompactWindowsIndependent()
    {
        var build = typeof(CSDI<double>).GetMethod("BuildCsdiSlots", BindingFlags.NonPublic | BindingFlags.Instance, null,
            new[] { typeof(Tensor<double>), typeof(Tensor<double>) }, null);
        Assert.NotNull(build);
        var target = new Tensor<double>(new[] { 2, 1 }, new Vector<double>(new[] { 3d, 9d }));
        IReadOnlyList<Tensor<double>> Slots(params int[] shape)
        {
            using var model = Csdi(5, length: 1);
            var input = new Tensor<double>(shape, new Vector<double>(new[] { 2d, 11d }));
            return Assert.IsAssignableFrom<IReadOnlyList<Tensor<double>>>(
                build.Invoke(model, new object[] { input, target }));
        }

        var compact = Slots(2, 1);
        var expanded = Slots(2, 1, 1);
        Assert.Equal(6, compact.Count);
        Assert.Equal(new[] { 0d, 0d }, compact[5].ToArray());
        for (int slot = 0; slot < compact.Count; slot++)
        {
            Assert.Equal(2, compact[slot].Shape[0]);
            Assert.Equal(expanded[slot].Shape.ToArray(), compact[slot].Shape.ToArray());
            Assert.Equal(expanded[slot].ToArray(), compact[slot].ToArray());
        }
    }

    private sealed class WindowSquaredError : MeanSquaredErrorLoss<double>
    {
        public double Expected { get; private set; }
        public int Calls { get; private set; }

        public override Tensor<double> ComputeTapeLoss(Tensor<double> predicted, Tensor<double> target)
        {
            Calls++;
            Assert.Equal(new[] { 32 * 2, 2 * Length }, predicted.Shape.ToArray());
            Assert.Equal(predicted.Shape.ToArray(), target.Shape.ToArray());
            var labels = target.ToArray();
            for (int row = 0; row < 64; row++)
            {
                int offset = row * 2 * Length;
                double value = labels[offset + Length];
                Assert.True(row % 2 == 0 ? value > 0 : value < 0);
                for (int column = 0; column < 2 * Length; column++)
                    Assert.Equal(column >= Length / 2 && column < Length ? 0d : value, labels[offset + column], 12);
            }
            Expected = predicted.ToArray().Zip(labels, (x, y) => (x - y) * (x - y)).Sum() / 64;
            return AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorMultiplyScalar(
                base.ComputeTapeLoss(predicted, target), (double)predicted.Shape[1]);
        }
    }

    [Fact]
    [Trait("category", "unit")]
    public void MgtsdEvaluatesEachWindowWithAllGranularitiesAsColumns()
    {
        var loss = new WindowSquaredError();
        using var model = Mgtsd(4, loss);
        var target = new Tensor<double>(new[] { 2, Length },
            new Vector<double>(Enumerable.Repeat(5d, Length).Concat(Enumerable.Repeat(-5d, Length)).ToArray()));
        double actual = ((ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(Waves(2, 1), target);
        Assert.Equal(1, loss.Calls);
        Assert.Equal(loss.Expected, actual, 9);
    }

    [Fact]
    [Trait("category", "unit")]
    public void Csdi_tells_the_first_the_middle_and_the_last_step_apart()
    {
        var build = typeof(CSDI<double>).GetMethod("BuildCsdiSlots", BindingFlags.NonPublic | BindingFlags.Instance, null,
            new[] { typeof(Tensor<double>), typeof(Tensor<double>), typeof(int[]), typeof(Tensor<double>) }, null);
        Assert.NotNull(build);
        var slots = Assert.IsAssignableFrom<IReadOnlyList<Tensor<double>>>(
            build?.Invoke(Csdi(5), new object[] { Waves(3, 1), Waves(3), new[] { 0, 2, 4 }, Waves(3) }));
        AssertFarApart(RowsOf(slots[4]));
    }

    [Fact]
    [Trait("category", "unit")]
    public void Mgtsd_tells_all_steps_apart()
    {
        // With three steps the single sine value was 0 for every one of them.
        var model = Mgtsd(3);
        var start = typeof(MGTSD<double>).GetMethod("OnTrainingStepStarting", BindingFlags.NonPublic | BindingFlags.Instance);
        var field = typeof(MGTSD<double>).GetField("_trainGuidanceAndStep", BindingFlags.NonPublic | BindingFlags.Instance);
        Assert.NotNull(start);
        var seen = new List<double[]>();
        for (int draw = 0; draw < 12; draw++)
        {
            start?.Invoke(model, new object[] { Waves(3, 1), Waves(3) });
            foreach (var row in RowsOf(Assert.IsType<Tensor<double>>(field?.GetValue(model))))
            {
                double[] step = row.Skip(Length).ToArray();
                if (!seen.Any(known => known.SequenceEqual(step))) seen.Add(step);
            }
        }

        Assert.Equal(3, seen.Count);
        AssertFarApart(seen);
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData("CSDI")]
    [InlineData("MGTSD")]
    public void A_file_from_before_the_repair_is_refused(string type)
    {
        Func<NeuralNetworkBase<double>> create = type == "CSDI" ? () => Csdi(4) : () => Mgtsd(4);
        var model = create();
        model.Predict(Waves(1, 1));
        byte[] saved = model.Serialize();

        // An older file has no layout entry: rename this one, so the reader does not find it.
        byte[] name = System.Text.Encoding.UTF8.GetBytes(type + ".$denoiserLayout");
        int at = Enumerable.Range(0, saved.Length - name.Length).Single(i => saved.Skip(i).Take(name.Length).SequenceEqual(name));
        saved[at] = (byte)'x';

        var error = Assert.Throws<InvalidDataException>(() => create().Deserialize(saved));
        Assert.Contains("Train the model again", error.Message);
    }
}
