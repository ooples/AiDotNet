using System;
using System.Linq;
using AiDotNet.Finance.Portfolio;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance.Portfolio;

/// <summary>
/// Issue #3004 item 7. SignatureInformedTransformer and GraphAttentionPortfolio embedded each time row of the
/// [lookback, assets] window and kept the first NumAssets outputs, i.e. the scores of the oldest row. As a result
/// permuting the assets did not permute the weights (max deviation 0.53 / 0.61), a +20% shock moved the weights by
/// about 1e-13, and SignatureLevel 1 and 2 gave identical networks. Both models now score each asset from its own
/// token (signature + lead-lag + latest increment for SIT; return history + TMFG-neighbourhood history for GAP), with
/// weights shared across assets.
/// </summary>
public class PortfolioAssetTokenTests
{
    private const int Assets = 6;

    private static Tensor<double> Prices(int steps, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var data = new double[steps * Assets];
        for (int j = 0; j < Assets; j++)
        {
            double price = 100.0 + 5 * j;
            for (int t = 0; t < steps; t++)
            {
                price *= 1.0 + (rng.NextDouble() - 0.5) * 0.04;
                data[t * Assets + j] = price;
            }
        }

        return new Tensor<double>(new[] { steps, Assets }, new Vector<double>(data));
    }

    private static Tensor<double> Returns(int steps, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var data = Enumerable.Range(0, steps * Assets).Select(_ => (rng.NextDouble() - 0.5) * 0.04).ToArray();
        return new Tensor<double>(new[] { steps, Assets }, new Vector<double>(data));
    }

    private static readonly int[] Permutation = { 3, 0, 5, 1, 4, 2 };

    private static Tensor<double> PermuteColumns(Tensor<double> panel)
    {
        int steps = panel.Shape[0];
        var data = new double[panel.Length];
        for (int t = 0; t < steps; t++)
            for (int j = 0; j < Assets; j++)
                data[t * Assets + j] = panel[t * Assets + Permutation[j]];
        return new Tensor<double>(new[] { steps, Assets }, new Vector<double>(data));
    }

    private static void AssertPermutes(Vector<double> original, Vector<double> permuted)
    {
        Assert.Equal(Assets, original.Length);
        Assert.Equal(Assets, permuted.Length);
        for (int j = 0; j < Assets; j++)
            Assert.True(Math.Abs(permuted[j] - original[Permutation[j]]) <= 1e-9,
                $"asset {j}: permuted weight {permuted[j]} vs original {original[Permutation[j]]}");
    }

    private static double MaxDifference(Vector<double> a, Vector<double> b)
    {
        double max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }

    private static SignatureInformedTransformer<double> NewSit(int level = 2) => new(new SignatureInformedTransformerOptions<double>
    {
        NumAssets = Assets, LookbackWindow = 12, ModelDimension = 16, NumHeads = 2, DropoutRate = 0, SignatureLevel = level, Seed = 42,
    });

    private static GraphAttentionPortfolio<double> NewGap() => new(new GraphAttentionPortfolioOptions<double>
    {
        NumAssets = Assets, CorrelationWindow = 40, VolatilityLookback = 10, NumHeads = 2, AttentionFeatureDimension = 8,
        DropoutRate = 0, Seed = 42,
    });

    [Fact]
    public void Sit_scores_one_value_per_asset_and_permutes_with_the_assets()
    {
        var model = NewSit();
        var prices = Prices(12, 1);

        Assert.Equal(new[] { Assets }, model.Predict(prices).Shape.ToArray());
        AssertPermutes(model.OptimizePortfolio(prices), model.OptimizePortfolio(PermuteColumns(prices)));
    }

    [Fact]
    public void Sit_weights_respond_to_the_latest_prices_and_to_the_signature_level()
    {
        var model = NewSit();
        var prices = Prices(12, 2);
        var shocked = new Tensor<double>(prices.Shape.ToArray(), new Vector<double>(prices.ToArray()));
        shocked[(11 * Assets) + 2] *= 1.2;   // +20% on asset 2 at the most recent step

        Assert.True(MaxDifference(model.OptimizePortfolio(prices), model.OptimizePortfolio(shocked)) > 1e-6,
            "A shock to the latest price must move the allocation.");
        Assert.True(MaxDifference(NewSit(1).Predict(prices).ToVector(), NewSit(2).Predict(prices).ToVector()) > 1e-9,
            "SignatureLevel must reach the network.");
    }

    [Fact]
    public void Gap_scores_one_value_per_asset_and_permutes_with_the_assets()
    {
        var model = NewGap();
        var returns = Returns(40, 3);

        Assert.Equal(new[] { Assets }, model.Predict(returns).Shape.ToArray());
        AssertPermutes(model.Predict(returns).ToVector(), model.Predict(PermuteColumns(returns)).ToVector());
    }

    [Fact]
    public void Gap_scores_respond_to_the_latest_returns()
    {
        var model = NewGap();
        var returns = Returns(40, 4);
        var shocked = new Tensor<double>(returns.Shape.ToArray(), new Vector<double>(returns.ToArray()));
        shocked[(39 * Assets) + 1] += 0.2;

        Assert.True(MaxDifference(model.Predict(returns).ToVector(), model.Predict(shocked).ToVector()) > 1e-6,
            "A shock to the latest return must move the scores.");
    }

    [Fact]
    public void Gap_aggregates_the_graph_with_learned_edge_attention()
    {
        // The paper's GAT layer is now the first layer; its LeakyReLU slope (an option nothing read) shapes the
        // edge coefficients, so it changes the scores.
        GraphAttentionPortfolio<double> New(double slope) => new(new GraphAttentionPortfolioOptions<double>
        {
            NumAssets = Assets, CorrelationWindow = 40, VolatilityLookback = 10, NumHeads = 2, AttentionFeatureDimension = 8,
            DropoutRate = 0, LeakyReLUSlope = slope, Seed = 42,
        });
        var returns = Returns(40, 6);

        Assert.True(MaxDifference(New(0.2).Predict(returns).ToVector(), New(0.9).Predict(returns).ToVector()) > 1e-9,
            "The edge-attention slope must reach the network.");
    }

    [Fact]
    public void Sit_attention_layers_carry_the_signature_bias()
    {
        // MLP_beta of the signature-augmented bias reads each pair's signed area inside the trunk's attention; its
        // width (RelationalHiddenDimension, an option nothing read) therefore changes the scores.
        SignatureInformedTransformer<double> New(int relational) => new(new SignatureInformedTransformerOptions<double>
        {
            NumAssets = Assets, LookbackWindow = 12, ModelDimension = 16, NumHeads = 2, DropoutRate = 0,
            RelationalHiddenDimension = relational, Seed = 42,
        });
        var prices = Prices(12, 7);

        Assert.True(MaxDifference(New(8).Predict(prices).ToVector(), New(16).Predict(prices).ToVector()) > 1e-9,
            "The signature bias must reach the attention.");
    }

    [Fact]
    public void Attention_additive_logit_bias_enters_before_the_softmax()
    {
        var layer = new AiDotNet.NeuralNetworks.Layers.MultiHeadAttentionLayer<double>(2, 4);
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(9);
        var input = new Tensor<double>(new[] { 5, 8 });
        for (int i = 0; i < input.Length; i++) input[i] = rng.NextDouble() - 0.5;
        var plain = layer.Forward(input);

        Tensor<double> With(Func<int, int, int, double> bias)
        {
            var values = new double[2 * 5 * 5];
            for (int h = 0; h < 2; h++)
                for (int q = 0; q < 5; q++)
                    for (int k = 0; k < 5; k++)
                        values[(h * 5 + q) * 5 + k] = bias(h, q, k);
            layer.AdditiveLogitBias = new Tensor<double>(new[] { 1, 2, 5, 5 }, new Vector<double>(values));
            try { return layer.Forward(input); }
            finally { layer.AdditiveLogitBias = null; }
        }

        var zero = With((h, q, k) => 0.0);
        var rowConstant = With((h, q, k) => 3.0 * q + h);   // constant over keys: cancels in the softmax
        for (int i = 0; i < plain.Length; i++)
        {
            Assert.Equal(plain[i], zero[i], 10);
            Assert.Equal(plain[i], rowConstant[i], 10);
        }

        var focused = With((h, q, k) => k == 3 ? 200.0 : 0.0);   // every query attends to key 3 alone
        for (int q = 1; q < 5; q++)
            for (int d = 0; d < 8; d++)
                Assert.Equal(focused[0, d], focused[q, d], 8);
    }

    private static Vector<double> Values(int count, Func<int, double> value)
    {
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = value(i);
        return new Vector<double>(values);
    }

    [Fact]
    public void Gap_graph_attention_layer_matches_torch_geometric_gatconv()
    {
        // #3004 item 7: GraphAttentionPortfolio's first layer is the GAT layer of Velickovic et al. (2018). Reference:
        // torch_geometric.nn.GATConv(3, 2, heads=2, concat=True, negative_slope=0.2, add_self_loops=False) with the same
        // weights (lin.weight = [W_0^T; W_1^T], att_dst = self half, att_src = neighbour half), float64, on the graph
        // below (self-loops on the diagonal, as AssetGraphBuilder.AdjacencyMask builds it).
        const int nodes = 4, inputs = 3, width = 2, heads = 2;
        var layer = new AiDotNet.NeuralNetworks.Layers.GraphAttentionLayer<double>(
            inputs, width, heads, 0.2, 0.0, new AiDotNet.ActivationFunctions.IdentityActivation<double>(), concatenateHeads: true);
        var parameters = Vector<double>.Concatenate(Vector<double>.Concatenate(
            Values(heads * inputs * width, i => 0.3 * Math.Sin(0.5 * i + 0.2)),
            Values(heads * 2 * width, i => 0.4 * Math.Cos(0.8 * i + 0.1))),
            Values(heads * width, i => 0.05 * (i + 1)));
        Assert.Equal(parameters.Length, (int)layer.ParameterCount);
        layer.SetParameters(parameters);
        layer.SetAdjacencyMatrix(new Tensor<double>(new[] { nodes, nodes },
            new Vector<double>(new double[] { 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1 })));
        var x = new Tensor<double>(new[] { nodes, inputs },
            new Vector<double>(new[] { 0.5, -0.2, 1.0, 0.1, 0.7, -0.4, -0.6, 0.3, 0.2, 0.9, -0.8, 0.05 }));

        var output = layer.Forward(x);

        double[] expected =
        {
            0.09791600132523137, 0.19005007738552432, 0.11874665172067839, 0.12139612175146362,
            0.18836467291930298, 0.21127659777353786, 0.010150572589776724, 0.07749386408227331,
            0.15057384667806367, 0.18591423291257944, 0.049756405650129454, 0.1074883144204102,
            0.07755424572426975, 0.15283645827406886, 0.13176833026958512, 0.15364681774417183,
        };
        Assert.Equal(expected.Length, output.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], output.GetFlat(i), 12);
    }

    [Fact]
    public void Attention_additive_logit_bias_matches_torch_sdpa_attn_mask()
    {
        // The SIT signature bias enters the trunk attention as an additive logit term (softmax(QK^T / sqrt(d) + B)).
        // Reference: torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=B) with Q = X Wq, K = X Wk,
        // V = X Wv and the output X' = context Wo + bo, float64.
        const int embedding = 8, headCount = 2, length = 5;
        var layer = new AiDotNet.NeuralNetworks.Layers.MultiHeadAttentionLayer<double>(headCount, embedding / headCount);
        var x = new Tensor<double>(new[] { length, embedding },
            Values(length * embedding, i => 0.3 * Math.Sin(1.3 * (i / embedding) + 0.4 * (i % embedding))));
        layer.Forward(x);
        Vector<double> Block(int count, double offset) => Values(count, i => 0.2 * Math.Sin(0.37 * i + offset));
        var parameters = Vector<double>.Concatenate(Vector<double>.Concatenate(Vector<double>.Concatenate(Vector<double>.Concatenate(
            Block(embedding * embedding, 0.1), Block(embedding * embedding, 0.7)), Block(embedding * embedding, 1.3)),
            Block(embedding * embedding, 1.9)), Block(embedding, 2.5));
        Assert.Equal(parameters.Length, (int)layer.ParameterCount);
        layer.SetParameters(parameters);
        layer.AdditiveLogitBias = new Tensor<double>(new[] { 1, headCount, length, length },
            Values(headCount * length * length, i => 0.5 * Math.Cos(0.61 * i)));

        Tensor<double> output;
        try { output = layer.Forward(x); }
        finally { layer.AdditiveLogitBias = null; }

        double[] expected =
        {
            0.11849977656456649, 0.05227012489566676, -0.02103404296762074, -0.09149135179039691, -0.14956573535367665,
            -0.187397098281419, -0.19986514307630046, -0.18528237836557596, 0.12069928742642798, 0.05486095993859078,
            -0.018402541112537335, -0.08917534455430642, -0.1478786834511028, -0.18656733627305694, -0.20000497535739242,
            -0.18637287929285903, 0.1185919483182451, 0.05237184901294319, -0.020936534368810437, -0.09141125604146821,
            -0.1495138930385009, -0.18738052601415195, -0.1998860838355727, -0.1853379979178575, 0.12060995192278204,
            0.05475935326416762, -0.018502666971012993, -0.08926043803160152, -0.147937227544257, -0.18659140731370458,
            -0.19999131544310422, -0.18632333722895233, 0.11870112697620103, 0.05249475052901033, -0.020816544138274707,
            -0.09131041721126727, -0.1494458536712461, -0.18735449491901415, -0.19990558419916138, -0.1854003904574413,
        };
        Assert.Equal(expected.Length, output.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], output.GetFlat(i), 12);
    }
}
