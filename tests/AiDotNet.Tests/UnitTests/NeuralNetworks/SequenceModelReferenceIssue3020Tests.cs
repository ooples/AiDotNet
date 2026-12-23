using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Issue #3020: sequence language-model blocks and embedding models against their reference implementations, in
/// float64 with every weight copied: the official xLSTM <c>parallel_stabilized_simple</c> mLSTM, the RWKV-LM
/// <c>RWKV_Tmix_x070</c> / <c>RWKV_CMix_x070</c> block, HF transformers <c>FalconMambaMixer</c> and
/// <c>Zamba2AttentionDecoderLayer</c> (5.27), and the residual and pooling definitions of the papers.
/// Weights are <c>amp * sin(phase + g k)</c>, g = 0.7548776662466927, filled in row-major order.
/// </summary>
public class SequenceModelReferenceIssue3020Tests
{
    private const double G = 0.7548776662466927;
    private const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;

    private static void FillSine(Tensor<double> t, double amp, double phase, double offset = 0.0)
    {
        var span = t.AsWritableSpan();
        for (int k = 0; k < span.Length; k++) span[k] = offset + amp * Math.Sin(phase + G * k);
    }

    private static Tensor<double> Sine(int[] shape, double amp, double phase)
    {
        var t = new Tensor<double>(shape);
        FillSine(t, amp, phase);
        return t;
    }

    private static object Field(object owner, string name)
    {
        for (var type = owner.GetType(); type is not null; type = type.BaseType)
        {
            var field = type.GetField(name, Private);
            if (field is not null)
                return field.GetValue(owner) ?? throw new InvalidOperationException($"{name} is null");
        }
        throw new InvalidOperationException($"{name} not found");
    }

    private static Tensor<double> TensorField(object owner, string name) => (Tensor<double>)Field(owner, name);

    private static void AssertClose(double[] expected, Tensor<double> actual, int precision)
    {
        var values = actual.ToArray();
        Assert.Equal(expected.Length, values.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], values[i], precision);
    }

    // RMSNorm over the last axis with unit gain and zero shift, as HybridBlockScheduler's fresh pre-norm.
    private static Tensor<double> RmsNorm(Tensor<double> x, double eps)
    {
        int width = x.Shape[x.Shape.Length - 1];
        var src = x.ToArray();
        var dst = new double[src.Length];
        for (int r = 0; r < src.Length / width; r++)
        {
            double ss = 0;
            for (int c = 0; c < width; c++) ss += src[r * width + c] * src[r * width + c];
            double inv = 1.0 / Math.Sqrt(ss / width + eps);
            for (int c = 0; c < width; c++) dst[r * width + c] = src[r * width + c] * inv;
        }
        return new Tensor<double>(dst, x.Shape.ToArray());
    }

    [Fact]
    public void XLstm_MatchesTheOfficialParallelStabilizedMLstm()
    {
        // xLSTM parallel_stabilized_simple bounds the normalizer at exp(-m) on the stabilized states, i.e. at 1 on
        // the unstabilized ones; the layer used to bound its stabilized states at 1, so its output depended on m.
        var layer = new ExtendedLSTMLayer<double>(sequenceLength: 6, modelDimension: 8, numHeads: 2);
        string[] names =
        {
            "_inputGateWeights", "_inputGateBias", "_forgetGateWeights", "_forgetGateBias", "_outputGateWeights",
            "_outputGateBias", "_queryWeights", "_keyWeights", "_valueWeights", "_outputProjectionWeights",
            "_outputProjectionBias",
        };
        double[] phases = { 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1 };
        for (int i = 0; i < names.Length; i++) FillSine(TensorField(layer, names[i]), 0.5, phases[i]);

        var y = layer.Forward(Sine(new[] { 1, 6, 8 }, 1.0, 1.2));

        // torch: x + h W_p + b_p through the official backend (eps 1e-6), then LayerNorm(eps 1e-5).
        double[] expected =
        {
            1.4090527372959556, 1.2929743771288911, 0.49735807421596917, -0.54554638164336799, -1.2691402038535671, -1.2803026426192743, -0.57296926488091082, 0.4685733043563044,
            1.3293208498365892, 1.3587725643124049, 0.66952216656176899, -0.36396800716590361, -1.1802138486163996, -1.3357577613328717, -0.74609440859695408, 0.26841844500136602,
            1.2337351354459809, 1.3960663862980272, 0.81597246895460374, -0.19138782343538294, -1.0787264664263949, -1.3639619082584633, -0.89212879776437437, 0.080431005186003796,
            1.1279297577708969, 1.4104295539347842, 0.93927959559512186, -0.029549406604385466, -0.96970306422409513, -1.3704059954657093, -1.0139606026718235, -0.094019838334789427,
            1.0138644920490401, 1.406200899312835, 1.0437973215779528, 0.12354372920440435, -0.85459598766466616, -1.3592090293377757, -1.1161445515013033, -0.25745687364048681,
            0.88856984155355867, 1.385027210387336, 1.1347790472457071, 0.2737824906634605, -0.73019228014344062, -1.3316965582337497, -1.2039395314834753, -0.41633021998939612,
        };
        AssertClose(expected, y, 6);
    }

    [Fact]
    public void Rwkv7Block_MatchesTheRwkvLmX070Block()
    {
        // Channel mix value(relu(key(x_k))^2) with no receptance gate, and the r * k * r_k bonus on the replacement
        // key k~ = k * (1 + (a - 1) * k_a).
        var block = new RWKV7Block<double>(sequenceLength: 5, modelDimension: 8, numHeads: 2, ffnMultiplier: 2.0);
        string[] names =
        {
            "timeMixR", "timeMixK", "timeMixV", "timeMixA", "timeMixB", "receptanceWeights", "keyWeights",
            "valueWeights", "outputWeights", "w1", "w2", "aBias", "a1", "a2", "bBias", "kk", "ka", "rk", "timeMixG",
            "g1", "g2", "v0", "v1", "v2", "groupNormGamma", "groupNormBeta", "channelMixK", "channelKeyWeights",
            "channelValueWeights", "normGamma1", "normBeta1", "normGamma2", "normBeta2",
        };
        for (int i = 0; i < names.Length; i++)
        {
            bool gain = names[i] is "groupNormGamma" or "normGamma1" or "normGamma2";
            FillSine(TensorField(block, "_" + names[i]), 0.3, 0.3 + 0.1 * i, gain ? 1.0 : 0.0);
        }

        var y = block.Forward(Sine(new[] { 1, 5, 8 }, 1.0, 1.2));

        double[] expected =
        {
            0.85254805214097407, 0.87357095773160909, 0.41999214705284521, -0.26176388500304121, -0.80130641055410412, -0.90550777195500642, -0.51775648902685945, 0.15128633195773256,
            1.9032904486537032, 3.1792239575974799, 2.7279192458492538, 0.79456531478374515, -1.5704674155217404, -3.0822820710331511, -2.919525991343713, -1.1706228060054675,
            1.7384823978244586, 3.2475318331096581, 2.9922321127915366, 1.1112848321482871, -1.3734115588949516, -3.1119482050121952, -3.1597968240510212, -1.4909617753414097,
            1.5484581995712072, 3.192873879029853, 3.1026354821279769, 1.3267685604409607, -1.1699174662133913, -3.0309999022902598, -3.2453726545027353, -1.6965693096522423,
            1.32582189348489, 3.0612630108772496, 3.1335528226366431, 1.5034170506679065, -0.94350905321440659, -2.8778368249199646, -3.2486667672140332, -1.8545309563988455,
        };
        AssertClose(expected, y, 9);
    }

    [Fact]
    public void FalconMambaBlock_NormalizesBCAndTheTimeStep_LikeHfFalconMambaMixer()
    {
        var block = new MambaBlock<double>(5, 8, 4, 2, 4, -1, selectionNormEpsilon: 1e-6);
        string[] names =
        {
            "_inputProjectionWeights", "_inputProjectionBias", "_convWeights", "_convBias", "_xProjectionWeights",
            "_dtProjectionWeights", "_dtProjectionBias", "_aLog", "_dParam", "_outputProjectionWeights",
            "_outputProjectionBias",
        };
        for (int i = 0; i < names.Length; i++) FillSine(TensorField(block, names[i]), 0.4, 0.3 + 0.2 * i);

        var y = block.Forward(Sine(new[] { 1, 5, 8 }, 1.0, 0.9));

        // HF: x + FalconMambaMixer(x) (slow path), weights transposed to torch's [out, in], conv kernel flipped, run in
        // float64 throughout. HF's own mixer rounds the B/C/time-step RMSNorm, A_log, dt_proj.bias, D and the scan's B and
        // x to float32 even for a float64 model; those roundings moved the outputs by up to 4e-8 and are left out here.
        double[] expected =
        {
            1.2554668753705438, 1.3067256863863828, 0.6480544705814102, -0.3626977768236203, -1.1764002186644058, -1.3509770601674558, -0.7915825788818078, 0.19787021327283388,
            1.1211183649300196, 1.4811199318125874, 1.0364449519102337, 0.02868056451125367, -0.9946656654617541, -1.4776207254166882, -1.1578003198284441, -0.20895943911508247,
            0.7295888441254517, 1.3793186082086233, 1.2796793909350972, 0.4848041085920063, -0.573460037535766, -1.3201695061441305, -1.349645065088772, -0.6458729598608901,
            0.44123402135766354, 1.2195150250213862, 1.3352466172504698, 0.7255530673302246, -0.27832566921025664, -1.1309930598149438, -1.3692040716604557, -0.8635412211920226,
            0.37739841249776424, 1.106888176923258, 1.2350174864977737, 0.6921750638656874, -0.2267186346954549, -1.0224385347409901, -1.2626785632623094, -0.8169188937430856,
        };
        AssertClose(expected, y, 8);
    }

    [Fact]
    public void FalconMambaLanguageModelLayers_UseTheNormalizedMixer()
    {
        var blocks = AiDotNet.Helpers.LayerHelper<double>.CreateFalconMambaLayers(32, 8, 2, 4, 2, 8)
            .OfType<MambaBlock<double>>().ToList();
        Assert.Equal(2, blocks.Count);
        Assert.All(blocks, b => Assert.Equal(1e-6, (double)Field(b, "_selectionNormEpsilon")));
    }

    [Fact]
    public void HybridScheduler_AddsTheMambaResidualOnce()
    {
        // h + mixer(RMSNorm(h)); the standalone MambaBlock is the residual block n + mixer(n).
        var inner = new MambaBlock<double>(5, 8, 4);
        var scheduler = new HybridBlockScheduler<double>(5, new ILayer<double>[] { inner }, new[] { false },
            HybridSchedulePattern.Custom, 8);
        var standalone = new MambaBlock<double>(5, 8, 4);
        standalone.SetParameters(inner.GetParameters());

        var x = Sine(new[] { 1, 5, 8 }, 1.0, 0.6);
        var n = RmsNorm(x, 1e-6);
        var block = standalone.Forward(n).ToArray();
        var nv = n.ToArray();
        var xv = x.ToArray();
        var expected = new double[xv.Length];
        for (int i = 0; i < xv.Length; i++) expected[i] = xv[i] + (block[i] - nv[i]);

        AssertClose(expected, scheduler.Forward(x), 10);
    }

    [Fact]
    public void HybridScheduler_AddsTheAttentionResidualOnce()
    {
        // The standalone GLA layer is LayerNorm(n + mixer(n)); in the scheduler the block must add mixer(n) alone.
        var inner = new GatedLinearAttentionLayer<double>(5, 8, 2);
        var scheduler = new HybridBlockScheduler<double>(5, new ILayer<double>[] { inner }, new[] { true },
            HybridSchedulePattern.Custom, 8);
        var standalone = new GatedLinearAttentionLayer<double>(5, 8, 2);
        standalone.SetParameters(inner.GetParameters());

        var x = Sine(new[] { 1, 5, 8 }, 1.0, 0.6);
        var n = RmsNorm(x, 1e-6);
        var mixer = scheduler.Forward(x).ToArray();
        var xv = x.ToArray();
        var nv = n.ToArray();
        var sum = new double[xv.Length];
        for (int i = 0; i < xv.Length; i++) sum[i] = nv[i] + (mixer[i] - xv[i]);

        var expected = standalone.Forward(n).ToArray();
        var normalized = new double[sum.Length];
        for (int r = 0; r < 5; r++)
        {
            double mean = 0, variance = 0;
            for (int c = 0; c < 8; c++) mean += sum[r * 8 + c] / 8;
            for (int c = 0; c < 8; c++) variance += (sum[r * 8 + c] - mean) * (sum[r * 8 + c] - mean) / 8;
            for (int c = 0; c < 8; c++) normalized[r * 8 + c] = (sum[r * 8 + c] - mean) / Math.Sqrt(variance + 1e-5);
        }
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], normalized[i], 9);
    }

    [Fact]
    public void Zamba2SharedTransformer_MatchesHfZamba2AttentionDecoderLayer()
    {
        const int d = 8, heads = 2, rank = 4, ffn = 16, w = 2 * d;
        var scheduler = new HybridBlockScheduler<double>(5,
            new ILayer<double>[] { new Mamba2Block<double>(5, d, 4, 2), new Mamba2Block<double>(5, d, 4, 2) },
            new[] { false, true }, HybridSchedulePattern.ZambaStyle, d);
        long before = scheduler.ParameterCount;

        scheduler.EnableSharedAttention(heads, rank, ffn);

        long shared = w + 3L * w * w + w * d + d + d * 2L * ffn + ffn * d;
        long perInvocation = 3L * 2 * w * rank + d * rank + rank * 2L * ffn + d * d;
        Assert.Equal(before + shared + perInvocation, scheduler.ParameterCount);

        var sharedTensors = (List<Tensor<double>>)Field(scheduler, "_sharedTensors");
        for (int i = 0; i < sharedTensors.Count; i++)
        {
            bool gain = sharedTensors[i].Shape.Length == 1;
            FillSine(sharedTensors[i], gain ? 0.1 : 0.3, 0.2 + 0.1 * i, gain ? 1.0 : 0.0);
        }
        var invocationTensors = (List<Tensor<double>>)Field(scheduler, "_invocationTensors");
        for (int m = 0; m < invocationTensors.Count; m++) FillSine(invocationTensors[m], 0.3, 1.5 + 0.1 * m);

        var t = scheduler.SharedTransformerForward(
            Sine(new[] { 1, 5, d }, 1.0, 0.4), Sine(new[] { 1, 5, d }, 0.8, 2.1), 0);

        // HF Zamba2AttentionDecoderLayer (use_shared_attention_adapter, gelu_pytorch_tanh, causal eager attention),
        // then the hybrid layer's linear, run in float64 throughout. HF's Zamba2RMSNorm and eager softmax compute in
        // float32 even for a float64 model; those roundings moved the outputs by up to 4e-8 and are left out here.
        double[] expected =
        {
            0.2719740634882336, 0.22230197730259044, 0.0518556151132519, -0.14676334566482718, -0.26564735747111834, -0.24020801390212887, -0.08426623701547856, 0.11745648114119589,
            0.27328225920953686, 0.22642540891098883, 0.05655406651531322, -0.14404249263880128, -0.26638231303913, -0.24399948459995194, -0.08905435754602867, 0.11427304522177961,
            0.27512770342983955, 0.23216508712896353, 0.06306967321842508, -0.14029081657300208, -0.2674328129116761, -0.24928143511596196, -0.09569813173592276, 0.10987693849907346,
            0.2797555511708716, 0.24635326908745148, 0.07910990256472619, -0.1311130241171622, -0.2701036533874485, -0.2623498695865959, -0.11206422015210316, 0.09910471614747296,
            0.30755880643435274, 0.3386341006015245, 0.18573312597176034, -0.06807466060511047, -0.28489821542416655, -0.3469396305604834, -0.22049247170225827, 0.02574587820712762,
        };
        AssertClose(expected, t, 7);
    }

    [Fact]
    public void Zamba2Layers_HaveTheSharedAttentionBlock()
    {
        var scheduler = AiDotNet.Helpers.LayerHelper<double>.CreateZamba2Layers(32, 16, 4, 8, 2, 2, 8)
            .OfType<HybridBlockScheduler<double>>().Single();
        Assert.Equal(2, ((int[])Field(scheduler, "_invocationOfBlock")).Count(j => j >= 0));
        Assert.NotEmpty((List<Tensor<double>>)Field(scheduler, "_sharedTensors"));
    }

    // Positions [start, start + length) of a [1, seq, width] tensor.
    private static Tensor<double> Positions(Tensor<double> x, int start, int length)
    {
        int width = x.Shape[2];
        var data = new double[length * width];
        Array.Copy(x.ToArray(), start * width, data, 0, data.Length);
        return new Tensor<double>(data, new[] { 1, length, width });
    }

    // Feeds x in chunks of the given lengths and concatenates the outputs along the sequence.
    private static double[] Chunked(Func<Tensor<double>, Tensor<double>> forward, Tensor<double> x, params int[] lengths)
    {
        var outputs = new List<double>();
        int start = 0;
        foreach (int length in lengths)
        {
            outputs.AddRange(forward(Positions(x, start, length)).ToArray());
            start += length;
        }
        Assert.Equal(x.Shape[1], start);
        return outputs.ToArray();
    }

    [Fact]
    public void Rwkv7Block_ChunkedInferenceMatchesTheFullForward()
    {
        // RWKV-7 streaming: the WKV state (and the token shifts) carried across inference calls make chunked and
        // token-by-token decoding equal one forward over the whole sequence.
        var block = new RWKV7Block<double>(sequenceLength: 7, modelDimension: 8, numHeads: 2, ffnMultiplier: 2.0);
        var tensors = new[]
        {
            "_timeMixR", "_timeMixK", "_timeMixV", "_timeMixA", "_timeMixB", "_receptanceWeights", "_keyWeights",
            "_valueWeights", "_outputWeights", "_w1", "_w2", "_aBias", "_a1", "_a2", "_bBias", "_kk", "_ka", "_rk",
            "_timeMixG", "_g1", "_g2", "_v0", "_v1", "_v2", "_channelMixK", "_channelKeyWeights", "_channelValueWeights",
        };
        for (int i = 0; i < tensors.Length; i++) FillSine(TensorField(block, tensors[i]), 0.3, 0.3 + 0.1 * i);
        block.SetTrainingMode(false);
        var x = Sine(new[] { 1, 7, 8 }, 1.0, 1.2);

        block.ResetState();
        var full = block.Forward(x).ToArray();

        block.ResetState();
        var chunked = Chunked(t => block.Forward(t), x, 3, 2, 2);
        block.ResetState();
        var stepwise = Chunked(t => block.Forward(t), x, 1, 1, 1, 1, 1, 1, 1);

        for (int i = 0; i < full.Length; i++)
        {
            Assert.True(Math.Abs(full[i] - chunked[i]) <= 1e-5, $"chunked [{i}]: {chunked[i]} vs {full[i]}");
            Assert.True(Math.Abs(full[i] - stepwise[i]) <= 1e-5, $"step [{i}]: {stepwise[i]} vs {full[i]}");
        }
    }

    [Fact]
    public void HybridScheduler_CarryingStateAcrossCalls_ChunkedInferenceMatchesTheFullForward()
    {
        // Mamba (SSM state + conv window), GLA (matrix state), Mamba-2 (SSD state + conv window) and the Zamba2 shared
        // attention (key/value cache), as mamba_ssm's step/forward parity: chunks and single tokens reproduce the
        // one-shot fused forward.
        var blocks = new ILayer<double>[]
        {
            new MambaBlock<double>(7, 8, 4), new GatedLinearAttentionLayer<double>(7, 8, 2), new Mamba2Block<double>(7, 8, 4, 2),
        };
        var scheduler = new HybridBlockScheduler<double>(7, blocks, new[] { false, true, false },
            HybridSchedulePattern.ZambaStyle, 8);
        scheduler.EnableSharedAttention(2, 4, 16);
        scheduler.SetTrainingMode(false);
        foreach (var block in blocks) block.SetTrainingMode(false);
        var x = Sine(new[] { 1, 7, 8 }, 1.0, 0.7);

        scheduler.CarriesStateAcrossCalls = false;
        var full = scheduler.Forward(x).ToArray();
        var again = scheduler.Forward(x).ToArray();
        Assert.Equal(full, again);   // without carrying, every call is a fresh sequence

        scheduler.CarriesStateAcrossCalls = true;
        var chunked = Chunked(t => scheduler.Forward(t), x, 3, 2, 2);
        scheduler.ResetState();
        var stepwise = Chunked(t => scheduler.Forward(t), x, 1, 1, 1, 1, 1, 1, 1);

        for (int i = 0; i < full.Length; i++)
        {
            Assert.True(Math.Abs(full[i] - chunked[i]) <= 1e-5, $"chunked [{i}]: {chunked[i]} vs {full[i]}");
            Assert.True(Math.Abs(full[i] - stepwise[i]) <= 1e-5, $"step [{i}]: {stepwise[i]} vs {full[i]}");
        }
    }

    private sealed class CharTokenizer : ITokenizer
    {
        public IVocabulary Vocabulary => throw new NotSupportedException();
        public SpecialTokens SpecialTokens => new SpecialTokens();
        public int VocabularySize => 128;

        public TokenizationResult Encode(string text, EncodingOptions? options = null)
        {
            var ids = text.Select(c => c % 128).ToList();
            return new TokenizationResult(ids.Select(i => i.ToString()).ToList(), ids);
        }

        public List<TokenizationResult> EncodeBatch(List<string> texts, EncodingOptions? options = null)
            => texts.Select(t => Encode(t)).ToList();
        public string Decode(List<int> tokenIds, bool skipSpecialTokens = true) => "";
        public List<string> DecodeBatch(List<List<int>> tokenIdsBatch, bool skipSpecialTokens = true) => new List<string>();
        public List<string> Tokenize(string text) => new List<string>();
        public List<int> ConvertTokensToIds(List<string> tokens) => new List<int>();
        public List<string> ConvertIdsToTokens(List<int> ids) => new List<string>();
    }

    [Fact]
    public void Instructor_MeanPoolsTheTextTokensOnly()
    {
        // INSTRUCTOR (Su et al. 2023, sec. 2.1): encode instruction + text together, mean-pool the text tokens.
        var options = new InstructorEmbeddingOptions
        {
            VocabSize = 128, EmbeddingDimension = 16, NumLayers = 1, NumHeads = 2, FeedForwardDim = 32,
            MaxSequenceLength = 64,
        };
        var model = new InstructorEmbedding<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: 16, outputSize: 16),
            options, new CharTokenizer());

        const string instruction = "Represent the title: ";
        const string text = "graph networks";
        var embedding = model.EmbedWithInstruction(text, instruction).ToArray();

        // Instruction tokens are marked by adding the vocabulary size; without marks every token is pooled.
        double[] Ids(int marked) => (instruction + text).Select((c, i) => (double)(c % 128 + (i < marked ? 128 : 0))).ToArray();
        double[] Predict(double[] ids) => model.Predict(new Tensor<double>(ids, new[] { 1, ids.Length })).ToArray();

        var expected = Predict(Ids(instruction.Length));
        for (int c = 0; c < 16; c++) Assert.Equal(expected[c], embedding[c], 10);
        Assert.True(Predict(Ids(0)).Zip(embedding, (x, y) => Math.Abs(x - y)).Max() > 1e-6, "The instruction was pooled too.");
    }

    [Fact]
    public void Matryoshka_ShorterEmbeddingsAreNormalizedPrefixes()
    {
        var options = new MatryoshkaEmbeddingOptions
        {
            VocabSize = 128, EmbeddingDimension = 16, NestedDimensions = new[] { 8, 16 },
            NumLayers = 1, NumHeads = 4, FeedForwardDim = 16, MaxSequenceLength = 32,
        };
        var model = new MatryoshkaEmbedding<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: 16, outputSize: 16),
            options, new CharTokenizer());

        var full = model.Embed("graph").ToArray();
        var half = model.EmbedResized("graph", 8).ToArray();
        double norm = Math.Sqrt(full.Take(8).Sum(v => v * v));
        Assert.Equal(8, half.Length);
        for (int c = 0; c < 8; c++) Assert.Equal(full[c] / norm, half[c], 10);
    }
}
