using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Document.LayoutAware;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Document;

/// <summary>
/// Document models from issue #2985 compared with their reference implementations (hard-coded reference outputs;
/// each test names the library, version and call that produced them).
/// </summary>
public class DocumentModelReferenceIssue2985Tests
{
    // Deterministic parameter block: value[i] = base + amp * sin(phase(key) + 0.7548776662466927 * i).
    private static double[] SineBlock(string key, int n, double baseValue, double amp)
    {
        long h = 0;
        foreach (char ch in key)
            h = (h * 131 + ch) % 2147483647;
        double phase = (h % 10007) * 0.001;
        return Enumerable.Range(0, n).Select(i => baseValue + amp * Math.Sin(phase + 0.7548776662466927 * i)).ToArray();
    }

    // Transformers numbers positions from padding_idx + 1, so its first row is unused; the table has 514 rows.
    private static double[] AfterPadding(double[] rows, int width) =>
        new double[width].Concat(rows).Concat(new double[width]).ToArray();

    [Fact(Timeout = 120000)]
    public async Task LiLT_EncodeDualStream_MatchesTransformersLiltForTokenClassification()
    {
        await Task.Yield();
        // Reference: transformers 5.27.1 (torch 2.15.0, float64) LiltForTokenClassification with
        // LiltConfig(vocab_size=20, hidden_size=24, num_hidden_layers=1, num_attention_heads=2, intermediate_size=96,
        // max_position_embeddings=514, max_2d_position_embeddings=1024, channel_shrink_ratio=4, num_labels=3,
        // type_vocab_size=1, hidden_act="gelu", layer_norm_eps=1e-12, dropouts 0). Every parameter block below is
        // copied into it under its transformers name (Linear weights transposed; position block row i = transformers row
        // i + 1, as transformers numbers positions from padding_idx + 1; token-type row zero; text-embedding LayerNorm
        // gamma 1, beta 0; blocks 2 to 5 are zero and belong to no parameter of the network), then
        // model(input_ids=[[3, 7, 2, 11, 5]], bbox=[boxes]).logits[0].
        var spec = new (int N, double Base, double Amp)[]
        {
            (480, 0.0, 0.5), (12288, 0.0, 0.5), (24576, 0.0, 0.0), (24576, 0.0, 0.0), (24576, 0.0, 0.0), (24576, 0.0, 0.0),
            (4096, 0.0, 0.5), (4096, 0.0, 0.5), (4096, 0.0, 0.5), (4096, 0.0, 0.5), (144, 0.0, 0.20412414523193154), (6, 0.0, 0.1),
            (3072, 0.0, 0.5), (6, 1.0, 0.1), (6, 0.0, 0.1), (576, 0.0, 0.20412414523193154), (24, 0.0, 0.1),
            (576, 0.0, 0.20412414523193154), (24, 0.0, 0.1), (576, 0.0, 0.20412414523193154), (24, 0.0, 0.1),
            (576, 0.0, 0.20412414523193154), (24, 0.0, 0.1), (24, 1.0, 0.1), (24, 0.0, 0.1), (2304, 0.0, 0.20412414523193154),
            (96, 0.0, 0.1), (2304, 0.0, 0.10206207261596577), (24, 0.0, 0.1), (24, 1.0, 0.1), (24, 0.0, 0.1),
            (36, 0.0, 0.4082482904638631), (6, 0.0, 0.1), (36, 0.0, 0.4082482904638631), (6, 0.0, 0.1),
            (36, 0.0, 0.4082482904638631), (6, 0.0, 0.1), (36, 0.0, 0.4082482904638631), (6, 0.0, 0.1), (6, 1.0, 0.1),
            (6, 0.0, 0.1), (144, 0.0, 0.4082482904638631), (24, 0.0, 0.1), (144, 0.0, 0.20412414523193154), (6, 0.0, 0.1),
            (6, 1.0, 0.1), (6, 0.0, 0.1), (72, 0.0, 0.20412414523193154), (3, 0.0, 0.1),
        };
        var blocks = spec.Select((s, k) => SineBlock($"LiLT.{k}", s.N, s.Base, s.Amp)).ToList();
        var state = new Dictionary<string, double[]>
        {
            ["embeddings.word_embeddings.weight"] = blocks[0],
            ["embeddings.position_embeddings.weight"] = AfterPadding(blocks[1], 24),
            ["embeddings.token_type_embeddings.weight"] = new double[24],
            ["embeddings.LayerNorm.weight"] = Enumerable.Repeat(1.0, 24).ToArray(),
            ["embeddings.LayerNorm.bias"] = new double[24],
            ["layout_embeddings.x_position_embeddings.weight"] = blocks[6],
            ["layout_embeddings.y_position_embeddings.weight"] = blocks[7],
            ["layout_embeddings.h_position_embeddings.weight"] = blocks[8],
            ["layout_embeddings.w_position_embeddings.weight"] = blocks[9],
            ["layout_embeddings.box_position_embeddings.weight"] = AfterPadding(blocks[12], 6),
        };
        int next = 10;
        void Linear(string name, int inputs, int outputs)
        {
            double[] weights = blocks[next++];
            state[$"{name}.weight"] = Enumerable.Range(0, inputs * outputs).Select(k => weights[((k % inputs) * outputs) + (k / inputs)]).ToArray();
            state[$"{name}.bias"] = blocks[next++];
        }
        void Norm(string name)
        {
            state[$"{name}.weight"] = blocks[next++];
            state[$"{name}.bias"] = blocks[next++];
        }
        Linear("layout_embeddings.box_linear_embeddings", 24, 6);
        next++; // The box position table, above.
        Norm("layout_embeddings.LayerNorm");
        const string Block = "encoder.layer.0.";
        foreach (var name in new[] { "attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense" })
            Linear(Block + name, 24, 24);
        Norm(Block + "attention.output.LayerNorm");
        Linear(Block + "intermediate.dense", 24, 96);
        Linear(Block + "output.dense", 96, 24);
        Norm(Block + "output.LayerNorm");
        foreach (var name in new[] { "attention.self.layout_query", "attention.self.layout_key", "attention.self.layout_value", "attention.layout_output.dense" })
            Linear(Block + name, 6, 6);
        Norm(Block + "attention.layout_output.LayerNorm");
        Linear(Block + "layout_intermediate.dense", 6, 24);
        Linear(Block + "layout_output.dense", 24, 6);
        Norm(Block + "layout_output.LayerNorm");
        double[] expected =
        {
            -0.07177448479341417, 0.05262267000775281, 0.14843049353672538, -0.0683885210989035, 0.04905297576976256,
            0.13984451789531055, 0.031806516357401365, 0.07700998098203235, 0.08037475028321467, 0.1884826955864882,
            0.11281889643917978, -0.02413819709224138, 0.36424024269624744, 0.15020402196089724, -0.1454364302135564,
        };

        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 5, outputSize: 3);
        using var m = new LiLT<double>(arch, new LiLTOptions
        {
            HiddenDim = 24, IntermediateDim = 96, NumHeads = 2, NumLayers = 1, VocabSize = 20, NumClasses = 3, PaddingTokenId = 0, MaxPositionEmbeddings = 514, LayerNormEpsilon = 1e-12,
        });
        m.SetTrainingMode(false);
        using var tokens = new Tensor<double>(new[] { 5 }, new Vector<double>(new double[] { 3, 7, 2, 11, 5 }));
        using var boxes = new Tensor<double>(new[] { 5, 4 }, new Vector<double>(new double[]
        {
            40, 60, 220, 90, 250, 60, 400, 95, 420, 58, 610, 92, 80, 300, 500, 340, 520, 310, 900, 350,
        }));
        m.LoadTorchWeights(TorchTensorSource.From((name, _) => state[name.Substring("lilt.".Length)]));
        // The head's weights are stored as inputs x outputs already.
        m.Layers.OfType<DenseLayer<double>>().Last().SetParameters(new Vector<double>(blocks[next].Concat(blocks[next + 1]).ToArray()));

        var logits = m.EncodeDualStream(tokens, boxes).ToVector().ToArray();
        Assert.Equal(expected.Length, logits.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(logits[i] - expected[i]) <= 1e-10, $"logit {i}: {logits[i]} vs transformers {expected[i]}");
    }
}
