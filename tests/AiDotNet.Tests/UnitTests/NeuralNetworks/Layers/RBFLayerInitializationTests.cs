using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers;

/// <summary>
/// RBFLayer places its centres on the first batch and sets widths to d_max / sqrt(2M) over the centres (Broomhead and Lowe 1988; Haykin 5.10).
/// The original Uniform(0, 1) draw could produce a width near 0, whose unit outputs exactly 0 for every input: the
/// generated Forward_DifferentInputs invariant failed whenever an unseeded run drew such widths.
/// </summary>
[Collection("NonParallelIntegration")]
public class RBFLayerInitializationTests
{
    private static double[] Widths(RBFLayer<double> layer)
    {
        // GetParameters is centres (outputSize x inputSize) then widths (outputSize).
        var p = layer.GetParameters();
        int count = layer.GetOutputShape()[0];
        var widths = new double[count];
        for (int i = 0; i < count; i++) widths[i] = p[p.Length - count + i];
        return widths;
    }

    private static double[] Centers(RBFLayer<double> layer, int inputSize)
    {
        var p = layer.GetParameters();
        int count = layer.GetOutputShape()[0];
        var centers = new double[count * inputSize];
        for (int i = 0; i < centers.Length; i++) centers[i] = p[i];
        return centers;
    }

    [Theory]
    [InlineData(4, 3)]
    [InlineData(16, 10)]
    [InlineData(2, 1)]
    public void Widths_are_the_center_spread_formula(int inputSize, int centers)
    {
        var layer = new RBFLayer<double>(inputSize, centers);
        var c = Centers(layer, inputSize);
        double maxSquared = 0;
        for (int a = 0; a < centers; a++)
        for (int b = a + 1; b < centers; b++)
        {
            double s = 0;
            for (int d = 0; d < inputSize; d++) s += (c[a * inputSize + d] - c[b * inputSize + d]) * (c[a * inputSize + d] - c[b * inputSize + d]);
            maxSquared = Math.Max(maxSquared, s);
        }
        double expected = maxSquared > 0 ? Math.Sqrt(maxSquared) / Math.Sqrt(2.0 * centers) : 1.0;
        foreach (var w in Widths(layer)) Assert.Equal(expected, w, 12);
    }

    [Fact]
    public void Every_placed_unit_answers_its_own_row_and_a_width_scaled_offset()
    {
        // Gaussian saturation depends on epsilon·d², so this checks activations, not epsilon. After placement on a batch
        // with one row per centre, unit i sits on row i: it must answer that row with exp(0) = 1 and an input one width
        // away along one axis with exp(-epsilon·w²) = exp(-1/2), and the two must differ. A saturated unit answers both
        // with 0. Repeated over many random batches, since a saturating width used to depend on the draw.
        const int dims = 8, centers = 6;
        for (int trial = 0; trial < 200; trial++)
        {
            var layer = new RBFLayer<double>(dims, centers);
            var batch = Batch(centers, dims, 1000 + trial);
            var atCentres = layer.Forward(batch);
            var widths = Widths(layer);
            for (int unit = 0; unit < centers; unit++)
            {
                var shifted = new Tensor<double>(new[] { 1, dims });
                for (int d = 0; d < dims; d++) shifted[d] = batch[unit * dims + d];
                shifted[0] += widths[unit];
                double onCentre = atCentres[unit * centers + unit];
                double offCentre = layer.Forward(shifted)[unit];
                Assert.Equal(1.0, onCentre, 9);
                Assert.Equal(Math.Exp(-0.5), offCentre, 9);
                Assert.NotEqual(onCentre, offCentre);
            }
        }
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    public void A_non_finite_first_batch_is_refused_and_placement_waits_for_a_finite_one(double bad)
    {
        const int dims = 4, centers = 3;
        var layer = new RBFLayer<double>(dims, centers);
        var before = layer.GetParameters().ToArray();
        var poisoned = Batch(6, dims, 11);
        poisoned[5] = bad;

        Assert.Throws<ArgumentException>(() => layer.Forward(poisoned));
        Assert.Equal(before, layer.GetParameters().ToArray());

        var finite = Batch(6, dims, 12);
        layer.Forward(finite);
        var c = Centers(layer, dims);
        for (int i = 0; i < centers; i++)
        for (int d = 0; d < dims; d++)
            Assert.Equal(finite[(i * 6 / centers) * dims + d], c[i * dims + d], 15);
    }
    [Fact]
    public void The_uniform_option_keeps_the_original_draw()
    {
        var layer = new RBFLayer<double>(8, 64, widthInitialization: RbfWidthInitialization.Uniform);
        var widths = Widths(layer);
        Assert.All(widths, w => Assert.InRange(w, 0.0, 1.0));
        Assert.True(widths.Distinct().Count() > 1, "uniform widths should differ from unit to unit");
    }

    [Fact]
    public void Single_center_falls_back_to_the_unit_gaussian()
    {
        var layer = new RBFLayer<double>(5, 1);
        Assert.Equal(1.0, Widths(layer)[0], 12);
    }

    private static Tensor<double> Batch(int rows, int dims, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(new[] { rows, dims });
        for (int i = 0; i < t.Length; i++) t[i] = rng.NextDouble();
        return t;
    }

    [Fact]
    public void First_batch_places_the_centres_on_evenly_spaced_rows()
    {
        const int dims = 4, centers = 3, rows = 9;
        var layer = new RBFLayer<double>(dims, centers);
        var batch = Batch(rows, dims, 5);
        layer.Forward(batch);
        var c = Centers(layer, dims);
        for (int i = 0; i < centers; i++)
        {
            int row = i * rows / centers;
            for (int d = 0; d < dims; d++) Assert.Equal(batch[row * dims + d], c[i * dims + d], 15);
        }
    }

    [Fact]
    public void Placement_happens_once_and_a_clone_never_repeats_it()
    {
        const int dims = 4, centers = 3;
        var layer = new RBFLayer<double>(dims, centers);
        layer.Forward(Batch(6, dims, 1));
        var placed = layer.GetParameters().ToArray();

        layer.Forward(Batch(6, dims, 2));
        Assert.Equal(placed, layer.GetParameters().ToArray());

        var clone = (RBFLayer<double>)layer.Clone();
        clone.Forward(Batch(6, dims, 3));
        Assert.Equal(placed, clone.GetParameters().ToArray());
    }

    [Theory]
    [InlineData(RbfCenterInitialization.FromFirstBatch, false)]
    [InlineData(RbfCenterInitialization.FromFirstBatch, true)]
    [InlineData(RbfCenterInitialization.FromFirstTrainingBatch, false)]
    [InlineData(RbfCenterInitialization.FromFirstTrainingBatch, true)]
    public void Eager_network_clone_preserves_pending_or_fitted_centers(RbfCenterInitialization mode, bool fitted)
    {
        const int dims = 4, centers = 3;
        using NeuralNetworkBase<double> source = mode == RbfCenterInitialization.FromFirstBatch
            ? new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: dims, outputSize: centers,
                layers: new List<ILayer<double>> { new RBFLayer<double>(dims, centers) }))
            : new RadialBasisFunctionNetwork<double>(new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: dims, outputSize: 1),
                options: new RadialBasisFunctionNetworkOptions { NumCenters = centers, UseTrainingExamplesAsCenters = true });
        var layer = Assert.Single(source.Layers.OfType<RBFLayer<double>>());
        layer.SetTrainingMode(true);
        if (fitted) layer.Forward(Batch(centers, dims, 41));
        var original = layer.GetParameters().ToArray();

        bool previous = NeuralNetworkBase<double>.UseCopyOnWriteDeepCopy;
        try
        {
            NeuralNetworkBase<double>.UseCopyOnWriteDeepCopy = false;
            using var copy = (NeuralNetworkBase<double>)source.DeepCopy();
            var clone = Assert.Single(copy.Layers.OfType<RBFLayer<double>>());
            Assert.NotSame(layer, clone);
            Assert.Equal(original, clone.GetParameters().ToArray());
            if (mode == RbfCenterInitialization.FromFirstTrainingBatch)
            {
                clone.SetTrainingMode(false);
                clone.Forward(Batch(centers, dims, 42));
                Assert.Equal(original, clone.GetParameters().ToArray());
            }

            var training = Batch(centers, dims, 43);
            clone.SetTrainingMode(true);
            clone.Forward(training);
            if (fitted) Assert.Equal(original, clone.GetParameters().ToArray());
            else Assert.Equal(training.ToArray(), Centers(clone, dims));
            Assert.Equal(original, layer.GetParameters().ToArray());
        }
        finally
        {
            NeuralNetworkBase<double>.UseCopyOnWriteDeepCopy = previous;
        }
    }

    [Fact]
    public void A_batch_smaller_than_the_layer_places_one_centre_per_row_and_keeps_the_rest()
    {
        const int dims = 4, centers = 5, rows = 2;
        var layer = new RBFLayer<double>(dims, centers);
        var before = Centers(layer, dims);
        var batch = Batch(rows, dims, 9);
        layer.Forward(batch);
        var after = Centers(layer, dims);
        for (int i = 0; i < centers; i++)
        for (int d = 0; d < dims; d++)
            Assert.Equal(i < rows ? batch[i * dims + d] : before[i * dims + d], after[i * dims + d], 15);
    }

    [Fact]
    public void RestoringFittedCentersDisarmsPendingPlacement()
    {
        var source = new RBFLayer<double>(4, 3);
        source.Forward(Batch(6, 4, 7));
        var expected = source.GetParameters().ToArray();
        using var stream = new System.IO.MemoryStream();
        using (var writer = new System.IO.BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
            source.Serialize(writer);
        foreach (var mode in new[] { RbfCenterInitialization.FromFirstBatch, RbfCenterInitialization.FromFirstTrainingBatch })
        {
            var restored = new RBFLayer<double>(4, 3, centerInitialization: mode);
            stream.Position = 0;
            using var reader = new System.IO.BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true);
            restored.Deserialize(reader);
            restored.SetTrainingMode(false);
            restored.Forward(Batch(6, 4, 8));
            Assert.Equal(expected, restored.GetParameters().ToArray());
            restored.SetTrainingMode(true);
            restored.Forward(Batch(6, 4, 9));
            Assert.Equal(expected, restored.GetParameters().ToArray());
        }
    }

    [Fact]
    public void Fitted_layer_state_keeps_the_original_center_and_width_layout()
    {
        // Earlier fitted layers store (width policy 0, center policy 1), followed by the center rows and widths.
        var layer = new RBFLayer<double>(2, 2, widthInitialization: (RbfWidthInitialization)0,
            centerInitialization: (RbfCenterInitialization)1);
        double[] fitted = { 1, -1, 3, 2, 0.5, 2 };
        layer.SetParameters(new Vector<double>(fitted));
        var response = layer.Forward(new Tensor<double>(new[] { 1.0, -1.0 }, new[] { 1, 2 }));
        Assert.Equal(1, response.GetFlat(0), 12);
        Assert.Equal(Math.Exp(-13.0 / 8), response.GetFlat(1), 12);
        Assert.Equal(fitted, layer.GetParameters().ToArray());
    }

    [Fact]
    public void As_initialized_keeps_the_centres_the_layer_was_given()
    {
        const int dims = 4, centers = 3;
        var layer = new RBFLayer<double>(dims, centers, centerInitialization: RbfCenterInitialization.AsInitialized);
        var before = layer.GetParameters().ToArray();
        layer.Forward(Batch(6, dims, 4));
        Assert.Equal(before, layer.GetParameters().ToArray());
    }
}
