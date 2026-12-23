using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Document.LayoutAware;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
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

    [Fact(Timeout = 120000)]
    public async Task LiLT_EncodeDualStream_MatchesTransformersLiltForTokenClassification()
    {
        await Task.Yield();
        // Reference: transformers 5.27.1 (torch 2.15.0, float64) LiltForTokenClassification with
        // LiltConfig(vocab_size=20, hidden_size=24, num_hidden_layers=1, num_attention_heads=2, intermediate_size=96,
        // max_position_embeddings=514, max_2d_position_embeddings=1024, channel_shrink_ratio=4, num_labels=3,
        // type_vocab_size=1, hidden_act="gelu", layer_norm_eps=1e-12, dropouts 0). Every parameter block below is
        // copied into it (Linear weights transposed; AiDotNet position row i = transformers row i + 1, as transformers
        // numbers positions from padding_idx + 1; token-type row zero; text-embedding LayerNorm gamma 1, beta 0), then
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
        // The text-embedding LayerNorm (gamma 1, beta 0) follows the word, position and four zero box tables.
        blocks.Insert(6, Enumerable.Repeat(1.0, 24).Concat(Enumerable.Repeat(0.0, 24)).ToArray());
        var values = blocks.SelectMany(b => b).ToArray();
        double[] expected =
        {
            -0.07177448479341417, 0.05262267000775281, 0.14843049353672538, -0.0683885210989035, 0.04905297576976256,
            0.13984451789531055, 0.031806516357401365, 0.07700998098203235, 0.08037475028321467, 0.1884826955864882,
            0.11281889643917978, -0.02413819709224138, 0.36424024269624744, 0.15020402196089724, -0.1454364302135564,
        };

        var arch = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 5, outputSize: 3);
        using var m = new LiLT<double>(arch, new LiLTOptions { HiddenDim = 24, NumHeads = 2, NumLayers = 1, VocabSize = 20, NumClasses = 3 });
        m.SetTrainingMode(false);
        using var tokens = new Tensor<double>(new[] { 5 }, new Vector<double>(new double[] { 3, 7, 2, 11, 5 }));
        using var boxes = new Tensor<double>(new[] { 5, 4 }, new Vector<double>(new double[]
        {
            40, 60, 220, 90, 250, 60, 400, 95, 420, 58, 610, 92, 80, 300, 500, 340, 520, 310, 900, 350,
        }));
        m.EncodeDualStream(tokens, boxes);
        Assert.Equal(values.Length, m.Layers.Sum(l => (int)l.ParameterCount));
        int offset = 0;
        foreach (var layer in m.Layers.Where(l => l.ParameterCount > 0))
        {
            int n = (int)layer.ParameterCount;
            layer.SetParameters(new Vector<double>(values.Skip(offset).Take(n).ToArray()));
            offset += n;
        }

        var logits = m.EncodeDualStream(tokens, boxes).ToVector().ToArray();
        Assert.Equal(expected.Length, logits.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(logits[i] - expected[i]) <= 1e-10, $"logit {i}: {logits[i]} vs transformers {expected[i]}");
    }
}
