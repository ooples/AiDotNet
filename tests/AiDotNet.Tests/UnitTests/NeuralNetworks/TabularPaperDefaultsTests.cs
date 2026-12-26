using System;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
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
    /// The authors' code only limits each gradient value to 2000 and the paper names no clipping, so by default the norm is
    /// not clipped. A file keeps the norm it names, except that finance TabNet clipped at 1 while its files named 2.
    /// </summary>
    [Fact]
    public void TabNet_DoesNotClipByDefault_AndAFileKeepsItsNorm()
    {
        Assert.Equal(0.0, new TabNetOptions<double>().MaxGradNorm);

        NeuralNetworkArchitecture<double> Architecture() => new(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 1);
        TabNetNetwork<double> Network(TabNetOptions<double> options) => new(Architecture(), options);
        using var plain = Network(new TabNetOptions<double> { NumFeatures = 4 });
        Assert.Equal(0.0, plain.MaxGradNormValue);
        using var clipped = Network(new TabNetOptions<double> { NumFeatures = 4, MaxGradNorm = 2.0 });
        plain.Deserialize(clipped.Serialize());
        Assert.Equal(2.0, plain.MaxGradNormValue);

        double FinanceNormAfterLoading(double saved, bool older)
        {
            using var from = new AiDotNet.Finance.Risk.TabNet<double>(
                Architecture(), new TabNetOptions<double> { NumFeatures = 4, MaxGradNorm = saved });
            byte[] file = from.Serialize();
            if (older) RenameEntry(file, "TabNet.$clippingNorm");
            using var to = new AiDotNet.Finance.Risk.TabNet<double>(Architecture(), new TabNetOptions<double> { NumFeatures = 4 });
            to.Deserialize(file);
            return Assert.IsType<TabNetOptions<double>>(to.GetOptions()).MaxGradNorm;
        }

        Assert.Equal(1.0, FinanceNormAfterLoading(2.0, older: true));
        Assert.Equal(5.0, FinanceNormAfterLoading(5.0, older: true));
        Assert.Equal(2.0, FinanceNormAfterLoading(2.0, older: false));
        Assert.Equal(0.0, FinanceNormAfterLoading(0.0, older: false));
    }

    // Files from before the entry was declared hold none of that name.
    private static void RenameEntry(byte[] file, string name)
    {
        byte[] wanted = System.Text.Encoding.UTF8.GetBytes(name);
        int at = file.AsSpan().IndexOf(wanted);
        Assert.True(at >= 0, $"The file holds no entry '{name}'.");
        file[at] = (byte)'_';
        Assert.Equal(-1, file.AsSpan().IndexOf(wanted));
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

    /// <summary>
    /// TabDPT's feature-attention block (on by default) returned its input unchanged, so its parameters were
    /// counted and trained but did nothing. It is now residual multi-head self-attention across the column tokens
    /// of each row, x + concat_h softmax(Q_h K_hᵀ / sqrt(d_h)) V_h W_O (Vaswani et al. 2017). The expected values
    /// here are that formula evaluated directly on the block's own weights.
    /// </summary>
    [Fact]
    public void TabDPT_FeatureAttention_IsResidualMultiHeadAttentionOverEachRowsTokens()
    {
        var model = new TabDPTRegression<double>(2, options: new TabDPTOptions<double>
        {
            Seed = 7, EmbeddingDimension = 4, NumHeads = 2, NumLayers = 1, OutputHeadDimensions = new[] { 4 },
            UseFeatureAttention = true,
        });
        var field = typeof(TabDPTBase<double>).GetField("_featureAttention",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
        Assert.NotNull(field);
        object block = field?.GetValue(model) ?? throw new InvalidOperationException("feature attention missing");
        var source = Assert.IsAssignableFrom<AiDotNet.Interfaces.IParameterSource<double>>(block);

        // Larger, distinct weights so the attention is far from uniform: Q, K, V, O, each [4, 4] row-major.
        const int e = 4, heads = 2, hd = 2, batch = 2, seq = 3;
        var weights = new double[4 * e * e];
        for (int i = 0; i < weights.Length; i++) weights[i] = Math.Sin(0.7 * i + 0.3) * 0.8;
        source.SetParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<double>(weights));

        var inputValues = new double[batch * seq * e];
        for (int i = 0; i < inputValues.Length; i++) inputValues[i] = Math.Cos(1.3 * i) * 1.5;
        var input = new Tensor<double>(inputValues, new[] { batch * seq, e });

        var forward = block.GetType().GetMethod("Forward", new[] { typeof(Tensor<double>), typeof(int), typeof(int) });
        Assert.NotNull(forward);
        var output = Assert.IsType<Tensor<double>>(forward?.Invoke(block, new object[] { input, batch, seq }));

        double W(int m, int r, int c) => weights[m * e * e + r * e + c];
        double[] Project(int m, int token)
        {
            var result = new double[e];
            for (int c = 0; c < e; c++)
                for (int r = 0; r < e; r++) result[c] += inputValues[token * e + r] * W(m, r, c);
            return result;
        }

        for (int b = 0; b < batch; b++)
        {
            for (int i = 0; i < seq; i++)
            {
                var merged = new double[e];
                var qi = Project(0, b * seq + i);
                for (int h = 0; h < heads; h++)
                {
                    var scores = new double[seq];
                    for (int j = 0; j < seq; j++)
                    {
                        var kj = Project(1, b * seq + j);
                        for (int d = 0; d < hd; d++) scores[j] += qi[h * hd + d] * kj[h * hd + d];
                        scores[j] /= Math.Sqrt(hd);
                    }
                    double max = scores.Max(), sum = 0;
                    for (int j = 0; j < seq; j++) { scores[j] = Math.Exp(scores[j] - max); sum += scores[j]; }
                    for (int j = 0; j < seq; j++)
                    {
                        var vj = Project(2, b * seq + j);
                        for (int d = 0; d < hd; d++) merged[h * hd + d] += scores[j] / sum * vj[h * hd + d];
                    }
                }

                for (int c = 0; c < e; c++)
                {
                    double expected = inputValues[(b * seq + i) * e + c];
                    for (int r = 0; r < e; r++) expected += merged[r] * W(3, r, c);
                    Assert.Equal(expected, output[b * seq + i, c], 10);
                }
            }
        }

        // And the block reaches the prediction: changing only its weights changes the output.
        var x = new Tensor<double>(new[] { 0.5, -1.0, 1.5, 0.25 }, new[] { 2, 2 });
        var before = model.Predict(x).ToArray();
        for (int i = 0; i < weights.Length; i++) weights[i] *= -1.5;
        source.SetParameters(new AiDotNet.Tensors.LinearAlgebra.Vector<double>(weights));
        var after = model.Predict(x).ToArray();
        Assert.True(before.Zip(after, (p, q) => Math.Abs(p - q)).Max() > 1e-6);
    }
}
