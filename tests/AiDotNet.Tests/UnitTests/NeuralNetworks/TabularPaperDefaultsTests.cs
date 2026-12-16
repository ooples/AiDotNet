using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Paper defaults and parameter registration of the tabular models: TabPFN (Hollmann et al. 2023), TabR
/// (Gorishniy et al. 2023) and TabNet's ghost batch norm (Arik and Pfister 2021).
/// </summary>
public class TabularPaperDefaultsTests
{
    private static Tensor<double> ContextFeatures() =>
        new Tensor<double>(new[] { 3, 2 }, new Vector<double>(new[] { 0.4, 0.7, 1.1, 0.2, 0.6, 0.9 }));

    [Fact]
    public void TabPFN_DefaultsToNoPositionalEncoding_SoTheContextIsASet()
    {
        Assert.False(new TabPFNOptions<double>().UsePositionalEncoding);
        Assert.Equal(4, new TabPFNOptions<double>().NumHeads);

        // Without positions, permuting the context rows (with their labels) cannot change a prediction.
        var model = new TabPFNRegression<double>(2, 1, new TabPFNOptions<double>
        {
            EmbeddingDimension = 8, NumLayers = 1, FeedForwardMultiplier = 2, OutputHeadDimensions = new[] { 4 }
        });
        var query = new Tensor<double>(new[] { 1, 2 }, new Vector<double>(new[] { 0.5, 0.5 }));

        model.SetContext(ContextFeatures(), new Tensor<double>(new[] { 3, 1 }, new Vector<double>(new[] { 0.1, 0.5, 0.9 })));
        double original = model.Predict(query)[0];
        model.SetContext(
            new Tensor<double>(new[] { 3, 2 }, new Vector<double>(new[] { 0.6, 0.9, 0.4, 0.7, 1.1, 0.2 })),
            new Tensor<double>(new[] { 3, 1 }, new Vector<double>(new[] { 0.9, 0.1, 0.5 })));
        double permuted = model.Predict(query)[0];

        Assert.Equal(original, permuted, 10);
    }

    [Fact]
    public void TabPFN_HeadsSplitTheEmbedding()
    {
        TabPFNOptions<double> Options(int heads) => new TabPFNOptions<double>
        {
            EmbeddingDimension = 8, NumHeads = heads, NumLayers = 1, FeedForwardMultiplier = 2,
            OutputHeadDimensions = new[] { 4 }
        };
        var single = new TabPFNRegression<double>(2, 1, Options(1));
        var multi = new TabPFNRegression<double>(2, 1, Options(4));

        // Heads re-slice the same projections, so the layouts agree and the same weights can be compared.
        var parameters = single.GetParameters();
        Assert.Equal(parameters.Length, multi.GetParameters().Length);
        multi.SetParameters(parameters);

        var labels = new Tensor<double>(new[] { 3, 1 }, new Vector<double>(new[] { 0.1, 0.5, 0.9 }));
        single.SetContext(ContextFeatures(), labels);
        multi.SetContext(ContextFeatures(), labels);
        var query = new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new[] { 0.5, 0.5, 1.0, -0.3 }));

        Assert.False(single.Predict(query).ToArray().SequenceEqual(multi.Predict(query).ToArray()),
            "Four heads with their own softmax must differ from one head over the whole embedding.");
        Assert.Throws<ArgumentException>(() => new TabPFNRegression<double>(2, 1, Options(3)));
    }

    [Fact]
    public void TabR_DefaultsToUnnormalizedKeys()
    {
        Assert.False(new TabROptions<double>().NormalizeEmbeddings);
    }

    [Fact]
    public void GhostBatchNorm_ScaleAndShiftAreRegisteredAndGetTapeGradients()
    {
        var bn = new GhostBatchNormalization<double>(2, virtualBatchSize: 128);
        // Two features: gamma and beta (2 each) are trainable; the running mean and variance (2 each) are
        // [Buffer] state, which the layer contract counts and serializes but never trains (as
        // BatchNormalizationLayer does), so the count and the parameter vector hold 8 and the tape sees 2 tensors.
        Assert.Equal(8, bn.ParameterCount);
        Assert.Equal(8, bn.GetParameters().Length);
        Assert.Equal(2, bn.GetTrainableParameters().Count);
        Assert.Equal(4, bn.GetTrainableParameters().Sum(tensor => tensor.Length));
        var gamma = bn.GetTrainableParameters()[0];
        var beta = bn.GetTrainableParameters()[1];

        // Columns [0, 2] and [1, 5]: batch means 1 and 3, variances 1 and 4, so the normalized values are
        // -/+ 1 / sqrt(1 + eps / var). With loss sum(c * y): dL/dbeta = sum_b c, dL/dgamma = sum_b c * xhat.
        var input = new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new[] { 0.0, 1.0, 2.0, 5.0 }));
        var weights = new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new[] { 0.5, -1.0, 2.0, 3.0 }));
        var engine = AiDotNetEngine.Current;
        System.Collections.Generic.Dictionary<Tensor<double>, Tensor<double>> gradients;
        using (var tape = new GradientTape<double>())
        {
            var loss = engine.ReduceSum(engine.TensorMultiply(bn.Forward(input), weights), new[] { 0, 1 }, false);
            gradients = tape.ComputeGradients(loss, new[] { gamma, beta });
        }

        double n0 = 1.0 / Math.Sqrt(1.0 + 1e-5 / 1.0);
        double n1 = 1.0 / Math.Sqrt(1.0 + 1e-5 / 4.0);
        Assert.Equal(-0.5 * n0 + 2.0 * n0, gradients[gamma][0], 9);
        Assert.Equal(1.0 * n1 + 3.0 * n1, gradients[gamma][1], 9);
        Assert.Equal(2.5, gradients[beta][0], 9);
        Assert.Equal(2.0, gradients[beta][1], 9);
    }

    [Fact]
    public void AttentiveTransformer_CountsItsGhostBatchNorm()
    {
        var layer = new AttentiveTransformerLayer<double>(3, 4);
        var processed = new Tensor<double>(new[] { 2, 3 }, new Vector<double>(new[] { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6 }));
        var prior = new Tensor<double>(new[] { 2, 4 });
        prior.Fill(1.0);
        _ = layer.Forward(processed, prior);

        // The 3 -> 4 projection (12 weights, 4 biases) plus the norm's gamma and beta (4 each) and its
        // running mean and variance buffers (4 each), which the layer contract counts and serializes.
        Assert.Equal(16 + 8 + 8, layer.ParameterCount);
        Assert.Equal(16 + 8 + 8, layer.GetParameters().Length);
    }

    // 32 deterministic rows of 4 features with a class label per row.
    private static (Tensor<double> x, int[] y) BatchRows()
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(11);
        var x = new Tensor<double>(new[] { 32, 4 });
        var y = new int[32];
        for (int i = 0; i < 32; i++)
        {
            y[i] = i % 3;
            for (int f = 0; f < 4; f++) x[i, f] = (f == y[i] ? 1.0 : 0.0) + (rng.NextDouble() - 0.5);
        }
        return (x, y);
    }

    private static Tensor<double> FirstRows(Tensor<double> x, int count)
    {
        int width = x.Shape[1];
        var rows = new Tensor<double>(new[] { count, width });
        for (int i = 0; i < count; i++)
            for (int f = 0; f < width; f++) rows[i, f] = x[i, f];
        return rows;
    }

    // A row's inference output must not depend on which other rows share its batch (pytorch-tabnet in eval mode,
    // the rtdl TabM reference and any per-row model): compares the first rows predicted alone against the full batch.
    private static void AssertBatchIndependent(Func<Tensor<double>, Tensor<double>> predict, Tensor<double> x, int count)
    {
        var full = predict(x);
        var alone = predict(FirstRows(x, count));
        int classes = full.Shape[1];
        Assert.Equal(new[] { count, classes }, alone.Shape.ToArray());
        for (int i = 0; i < count; i++)
            for (int c = 0; c < classes; c++)
                Assert.Equal(full[i, c], alone[i, c], 12);
    }

    /// <summary>
    /// Issue #2982 item 1: SetTrainingMode(false) did not reach the initial ghost batch norm, so inference kept
    /// normalizing the raw input with the current batch's statistics (8.6e-2 difference between a 10-row and a
    /// 150-row batch on Iris). In eval mode pytorch-tabnet's batch norms use running statistics.
    /// </summary>
    [Fact]
    public void TabNet_InferenceDoesNotDependOnTheBatch()
    {
        var (x, y) = BatchRows();
        var model = new TabNetClassifier<double>(4, 3, new TabNetOptions<double> { Seed = 42 });
        var targets = new Tensor<double>(new[] { 32 }, new Vector<double>(y.Select(v => (double)v).ToArray()));
        for (int step = 0; step < 5; step++) model.TrainStep(x, targets, 0.01);
        model.SetTrainingMode(false);
        AssertBatchIndependent(model.PredictProbabilities, x, 5);
    }

    /// <summary>
    /// Issue #2982 item 2: every BatchEnsemble layer re-tiled the already expanded batch, so 32 inputs gave 512
    /// probability rows and TrainStep threw. In the TabM reference only the first layer expands the batch to
    /// [B * k] and later layers keep that layout.
    /// </summary>
    [Fact]
    public void TabM_ReturnsOneRowPerInput_AndTrains()
    {
        var (x, y) = BatchRows();
        var model = new TabMClassifier<double>(4, 3, new TabMOptions<double> { Seed = 42 });
        var probabilities = model.PredictProbabilities(x);
        Assert.Equal(new[] { 32, 3 }, probabilities.Shape.ToArray());
        for (int i = 0; i < 32; i++)
            Assert.Equal(1.0, probabilities[i, 0] + probabilities[i, 1] + probabilities[i, 2], 10);
        Assert.Equal(32, model.Predict(x).Length);

        double loss = Convert.ToDouble(model.TrainStep(x, y, 0.01));
        Assert.True(!double.IsNaN(loss) && !double.IsInfinity(loss), "TabM training loss is not finite.");
        AssertBatchIndependent(model.PredictProbabilities, x, 5);
    }

    /// <summary>
    /// Issue #2982 item 4: TabDPT's attention mixed the rows of the batch (scores were [batch, batch]), so a row
    /// predicted alone differed from the same row inside a batch by up to 0.131. Attention now runs over each
    /// row's feature tokens, so the output is per row.
    /// </summary>
    [Fact]
    public void TabDPT_RowsDoNotAttendToEachOther()
    {
        var (x, y) = BatchRows();
        var model = new TabDPTClassifier<double>(4, 3, new TabDPTOptions<double>
        {
            Seed = 42, EmbeddingDimension = 8, NumHeads = 2, NumLayers = 2, OutputHeadDimensions = new[] { 8 },
        });
        var targets = new Vector<int>(y);
        for (int step = 0; step < 5; step++) model.TrainStep(x, targets, 0.05);
        AssertBatchIndependent(t => model.PredictProbabilities(t), x, 5);
    }
}
