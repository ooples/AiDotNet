using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Layers.SSM;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Tensors;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Layers.SSM;

/// <summary>
/// <see cref="RWKV5Layer{T}"/> (Eagle) and <see cref="RWKV6Layer{T}"/> (Finch) against a PyTorch float64 reference,
/// and the Eagle / Finch language models against RWKV-4 (issue #3003).
/// </summary>
/// <remarks>
/// The expected outputs were produced in PyTorch 2 (float64) by a script whose matrix-state recurrence is
/// <c>fla.ops.rwkv6.recurrent_naive.naive_recurrent_rwkv6</c> from flash-linear-attention 0.6.1 (scale = 1; RWKV-5 passes
/// the time-invariant log-decay -exp(time_decay) at every step), with the block wiring of BlinkDL RWKV-LM
/// <c>RWKV_TimeMix_RWKV5</c> (v5.2) and <c>RWKV_Tmix_x060</c> / <c>RWKV_CMix_x060</c>: pre-LayerNorm (eps 1e-5) residual
/// sub-layers, zero token shift before the first token, SiLU gate, per-head <c>F.group_norm</c> (eps 64e-5), and a
/// squared-ReLU channel mix. Shapes: batch 2, seqLen 5, modelDim 8, numHeads 2, mixLoraRank 2,
/// decayLoraRank 3, channel-mix width 28. The parameter vector, in the layers' declaration order, is
/// p[i] = 0.5 sin(1.37 i + 0.1) and the input is x[i] = 1.3 sin(0.71 i - 0.4) over the row-major [2, 5, 8] tensor.
/// </remarks>
public class RWKVEagleFinchReferenceTests
{
    private const int Batch = 2, SeqLen = 5, ModelDim = 8, Heads = 2;

    public RWKVEagleFinchReferenceTests()
    {
        TestModuleInitializer.EnsureInitialized();
    }

    [Fact(Timeout = 120000)]
    public async Task Eagle_block_matches_the_RWKV5_reference()
    {
        await Task.Yield();
        var layer = new RWKV5Layer<double>(SeqLen, ModelDim, Heads);
        Assert.Equal(944, layer.ParameterCount);
        AssertMatches(layer, EagleExpected);
    }

    [Fact(Timeout = 120000)]
    public async Task Finch_block_matches_the_RWKV6_reference()
    {
        await Task.Yield();
        var layer = new RWKV6Layer<double>(SeqLen, ModelDim, Heads, mixLoraRank: 2, decayLoraRank: 3);
        Assert.Equal(1168, layer.ParameterCount);
        AssertMatches(layer, FinchExpected);
    }

    [Fact(Timeout = 120000)]
    public async Task A_seed_assigned_after_construction_redraws_unmodified_weights()
    {
        await Task.Yield();
        // Layers built for an explicit architecture list get their model's seed only after construction.
        var eagleA = new RWKV5Layer<double>(SeqLen, ModelDim, Heads);
        var eagleB = new RWKV5Layer<double>(SeqLen, ModelDim, Heads);
        var finchA = new RWKV6Layer<double>(SeqLen, ModelDim, Heads, mixLoraRank: 2, decayLoraRank: 3);
        var finchB = new RWKV6Layer<double>(SeqLen, ModelDim, Heads, mixLoraRank: 2, decayLoraRank: 3);
        // A layer whose weights were assigned keeps them when a seed arrives.
        var assigned = new RWKV5Layer<double>(SeqLen, ModelDim, Heads);
        var values = new double[assigned.ParameterCount];
        for (int i = 0; i < values.Length; i++) values[i] = 0.01 * (i % 17);
        assigned.SetParameters(new Vector<double>(values));

        foreach (var layer in new LayerBase<double>[] { eagleA, eagleB, finchA, finchB, assigned })
            layer.RandomSeed = 1234;

        Assert.Equal(eagleA.GetParameters().ToArray(), eagleB.GetParameters().ToArray());
        Assert.Equal(finchA.GetParameters().ToArray(), finchB.GetParameters().ToArray());
        Assert.Equal(values, assigned.GetParameters().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task Eagle_and_Finch_are_not_RWKV4_and_NumHeads_changes_their_logits()
    {
        await Task.Yield();
        var tokens = new Tensor<double>(new[] { 1, 8 });
        for (int i = 0; i < 8; i++) tokens[new[] { 0, i }] = (i * 7 + 3) % 32;

        var rwkv4 = Logits(new RWKV4LanguageModel<double>(Arch(), new RWKV4Options { Seed = 42, VocabSize = 32, ModelDimension = 16, NumLayers = 2, NumHeads = 2, MaxSequenceLength = 8 }), tokens);
        var eagle = new double[3][];
        var finch = new double[3][];
        int[] heads = { 1, 2, 4 };
        for (int h = 0; h < heads.Length; h++)
        {
            eagle[h] = Logits(new EagleLanguageModel<double>(Arch(), new EagleOptions { Seed = 42, VocabSize = 32, ModelDimension = 16, NumLayers = 2, NumHeads = heads[h], MaxSequenceLength = 8 }), tokens);
            finch[h] = Logits(new FinchLanguageModel<double>(Arch(), new FinchOptions { Seed = 42, VocabSize = 32, ModelDimension = 16, NumLayers = 2, NumHeads = heads[h], MaxSequenceLength = 8 }), tokens);
        }

        Assert.True(MaxDiff(rwkv4, eagle[1]) > 1e-6, "Eagle logits equal RWKV-4's");
        Assert.True(MaxDiff(rwkv4, finch[1]) > 1e-6, "Finch logits equal RWKV-4's");
        Assert.True(MaxDiff(eagle[1], finch[1]) > 1e-6, "Finch logits equal Eagle's");
        // The parameter count does not depend on NumHeads, so every variant gets the same parameter vector and
        // only the head split differs.
        for (int a = 0; a < heads.Length; a++)
            for (int b = a + 1; b < heads.Length; b++)
            {
                Assert.True(MaxDiff(eagle[a], eagle[b]) > 1e-6, $"Eagle NumHeads {heads[a]} and {heads[b]} give the same logits");
                Assert.True(MaxDiff(finch[a], finch[b]) > 1e-6, $"Finch NumHeads {heads[a]} and {heads[b]} give the same logits");
            }
    }

    private static NeuralNetworkArchitecture<double> Arch() =>
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.TextGeneration, inputSize: 32, outputSize: 32);

    /// <summary>
    /// Logits after setting every parameter to 0.3 sin(1.37 i + 0.1). The reference initialization zeroes the
    /// projections that write into the residual stream, which makes any freshly built RWKV block an identity and
    /// would hide the block's math.
    /// </summary>
    private static double[] Logits(NeuralNetworkBase<double> model, Tensor<double> tokens)
    {
        var count = model.GetParameters().Length;
        var p = new double[count];
        for (int i = 0; i < count; i++) p[i] = 0.3 * Math.Sin(1.37 * i + 0.1);
        model.SetParameters(new Vector<double>(p));
        var logits = model.Predict(tokens).ToArray();
        Assert.All(logits, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        return logits;
    }

    private static double MaxDiff(double[] a, double[] b)
    {
        Assert.Equal(a.Length, b.Length);
        double max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }

    private static void AssertMatches(LayerBase<double> layer, double[] expected)
    {
        var p = new double[layer.ParameterCount];
        for (int i = 0; i < p.Length; i++) p[i] = 0.5 * Math.Sin(1.37 * i + 0.1);
        layer.SetParameters(new Vector<double>(p));
        var x = new double[Batch * SeqLen * ModelDim];
        for (int i = 0; i < x.Length; i++) x[i] = 1.3 * Math.Sin(0.71 * i - 0.4);

        var output = layer.Forward(new Tensor<double>(new[] { Batch, SeqLen, ModelDim }, new Vector<double>(x)));
        Assert.Equal(new[] { Batch, SeqLen, ModelDim }, output.Shape.ToArray());
        var got = output.ToArray();
        Assert.Equal(expected.Length, got.Length);
        for (int i = 0; i < got.Length; i++)
            Assert.True(Math.Abs(expected[i] - got[i]) <= 1e-10 * (1 + Math.Abs(expected[i])),
                $"output[{i}]: reference {expected[i]:R}, layer {got[i]:R}");
    }

    private static readonly double[] EagleExpected =
    {
        -0.5223296990357323, 0.4059357333100248, 1.128149447064194, 1.2821960214724852,
        0.8187536289812977, -0.017739803410006326, -0.8375930602184419, -1.2726346052836783,
        -1.1809065227766562, -0.2624264999750055, 0.651996237714761, 1.105674561142706,
        1.087159082620109, 0.7333922457290473, -0.00018978846082553374, -0.895157534850268,
        -0.8802174848235491, -0.7845288524086672, -0.5738989205930923, 0.30697742522030086,
        1.4208308025415455, 1.6443201992164589, 0.596261679187213, -0.7228878472313952,
        -0.5213688122272814, -0.9674027260675307, -1.3178468156351242, -0.5761229604970572,
        0.9721179444332809, 1.8290099331609388, 1.178834974738693, -0.0685025188604092,
        0.15327301174900632, -0.706642196562391, -1.6806999958301847, -1.3944379462623702,
        0.22425909752517867, 1.5158258397842792, 1.3769769856544145, 0.46885448853164696,
        0.35020821531555113, -0.5356942928548958, -1.1771830688582239, -1.2570373800253418,
        -0.7190418530012329, 0.17948517245730666, 0.9848148112363695, 1.299845461957811,
        1.0406862859945447, 0.34133821676596465, -0.6555194500805447, -1.3811607302569915,
        -1.2758607480727702, -0.4880947817850986, 0.41008772624279977, 0.9956564416769859,
        1.6402827372940654, 1.3629955050736544, -0.05954771327636967, -1.3692294606237694,
        -1.3445307461999827, -0.6407279466214938, -0.196676591292854, 0.03132593961921061,
        1.344935600200098, 1.6105965295910063, 0.7328944322008939, -0.45181327247123376,
        -0.9709863014370181, -0.9544232733301805, -0.8579554334669645, -0.5895654069198291,
        0.67952668451512, 1.43982914066107, 1.2291813387771369, 0.43075691922335596,
        -0.2950407848325266, -0.7706775423323884, -1.127118918175652, -1.1298079040355682,
    };

    private static readonly double[] FinchExpected =
    {
        -0.6136745922024788, 0.3510606137049033, 1.1943649998766015, 1.3616875214538717,
        0.7830187460322757, -0.11518604088351292, -0.8404254852687286, -1.1809000670256367,
        -1.5086882230235117, -0.2541031915939026, 1.006813423069173, 1.2233906846230063,
        0.8132078308195297, 0.4890957672200329, 0.2040335392714664, -0.5736501713913992,
        -1.801517742884305, -0.8305529204045209, 0.3657352798193759, 0.7107721188100276,
        0.6608798842525492, 0.9440413848645433, 1.0692264023833717, 0.19591091152426982,
        -1.6218065128312733, -1.0964049031904972, -0.24016838475098545, -0.010877470658830256,
        0.12677317613504097, 0.9541505136414137, 1.6630163285757416, 1.0390293185611028,
        -1.0381332081183763, -0.9650004333036747, -0.5867863181025996, -0.6892823875621878,
        -0.6018105854279916, 0.5066735497516383, 1.7780374375166297, 1.6648791783351564,
        0.29212099175551137, -0.9074635576605509, -1.261681256840796, -0.91342591535378,
        -0.49654449713667065, -0.06594157372403969, 0.6626407043021942, 1.4270303754876532,
        0.5339347643952425, 0.347843174185158, -0.1683341924458318, -1.1297521857614778,
        -1.678264804553424, -0.8554977004790522, 0.6793102751803717, 1.481333487119065,
        0.9786022053662493, 1.009328937361363, 0.42439053261334747, -0.7239617026113988,
        -1.5993217900786802, -1.3169660185835046, -0.1956109108527482, 0.7258897301289956,
        0.895877589181395, 1.3116224860411312, 1.0477903470148984, 0.0029871067788291633,
        -1.113734081848207, -1.447714063493718, -0.9049563022567151, -0.11466562990725082,
        0.33133920356605373, 1.2216935439958896, 1.4864596894714937, 0.7501990169257622,
        -0.4183964321522653, -1.149751922399683, -1.1420499007792964, -0.7698479975365156,
    };
}
