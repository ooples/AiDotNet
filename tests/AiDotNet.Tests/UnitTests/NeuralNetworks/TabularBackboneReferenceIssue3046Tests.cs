using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Issue #3046: tabular backbones checked against the papers' formulas, with expected values from PyTorch 2.x
/// (float64): <c>F.scaled_dot_product_attention</c> on SAINT's concatenated rows and on TabDPT's split heads, and the
/// GFLU recurrence of GANDALF (Joseph and Raj 2022).
/// </summary>
public class TabularBackboneReferenceIssue3046Tests
{
    private const double G = 0.7548776662466927;
    private const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;

    private static Tensor<double> Sine(int[] shape, double amp, double phase)
    {
        var t = new Tensor<double>(shape);
        var span = t.AsWritableSpan();
        for (int k = 0; k < span.Length; k++) span[k] = amp * Math.Sin(phase + G * k);
        return t;
    }

    private static Vector<double> SineVector(int n, double amp, double phase)
    {
        var v = new Vector<double>(n);
        for (int k = 0; k < n; k++) v[k] = amp * Math.Sin(phase + G * k);
        return v;
    }

    private static object Field(object owner, string name)
        => owner.GetType().GetField(name, Private)?.GetValue(owner)
           ?? (owner.GetType().BaseType?.GetField(name, Private)?.GetValue(owner))
           ?? throw new InvalidOperationException($"{name} not found");

    [Fact]
    public void SaintIntersampleAttention_AttendsOverEachRowsConcatenatedFeatures()
    {
        // torch: x.reshape(1, b, n*d) split into 2 heads of n*d/2, F.scaled_dot_product_attention, reshaped back.
        double[] expected =
        {
            0.13691640610100572, 0.11304075896403343, 0.027751281916739215, -0.072615168454577356, -0.13353057793366416, -0.1219002589852362, -0.084222545629142512, 0.040792220532797484, 0.14364501152379358, 0.16845701098051413, 0.10174812616176582, -0.020239422486379149,
            0.0043656568832567758, -0.083987317401071099, -0.12671088444535503, -0.10059378926806431, -0.019825169094296203, 0.071714252459952568, 0.17037931979409832, 0.1245255148085493, 0.011018335446942289, -0.10847498718931008, -0.16903501466882886, -0.1377601346787056,
            0.094682173445564288, 0.066079644433962775, 0.0015767545172016046, -0.0637827691891516, -0.094489799634749239, -0.073861537074439584, -0.063127514758963388, 0.039902517039493039, 0.1212539400165344, 0.13672940005439305, 0.077921245972564598, -0.023220683912043533,
            0.060193956411580783, -0.015616880995626321, -0.082943234735307417, -0.10520742013032269, -0.070313544447181422, 0.0027809245320903593, 0.11862797993524289, 0.11539429789985062, 0.049468133535166457, -0.043333536326401238, -0.11259256144856958, -0.12068125755543178,
        };
        var shape = new[] { 4, 3, 4 };
        var context = IntersampleAttentionLayer<double>.RowAttention(
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current,
            Sine(shape, 0.5, 0.1), Sine(shape, 0.5, 0.7), Sine(shape, 0.5, 1.3), numHeads: 2);

        Assert.Equal(shape, context.Shape.ToArray());
        var actual = context.ToArray();
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }

    [Fact]
    public void TabDpt_RejectsABackboneWithNoTokenMixing()
    {
        // NumLayers = 0 without feature attention leaves the [CLS] readout identical for every row.
        Assert.Throws<ArgumentException>(() => new TabDPTRegression<double>(6, 1,
            new AiDotNet.Models.Options.TabDPTOptions<double> { EmbeddingDimension = 8, NumHeads = 4, NumLayers = 0, UseFeatureAttention = false }));
        Assert.Throws<ArgumentException>(() => new TabDPTClassifier<double>(6, 3,
            new AiDotNet.Models.Options.TabDPTOptions<double> { EmbeddingDimension = 8, NumHeads = 4, NumLayers = 0, UseFeatureAttention = false }));
        // Feature attention alone still mixes the tokens.
        _ = new TabDPTRegression<double>(6, 1,
            new AiDotNet.Models.Options.TabDPTOptions<double> { EmbeddingDimension = 8, NumHeads = 4, NumLayers = 0, UseFeatureAttention = true });
    }

    [Fact]
    public void TabDptAttention_SplitsIntoNumHeads()
    {
        var model = new TabDPTRegression<double>(6, 1, new AiDotNet.Models.Options.TabDPTOptions<double> { EmbeddingDimension = 8, NumHeads = 4 });
        var blocks = (Array)Field(model, "_transformerBlocks");
        var block = blocks.GetValue(0) ?? throw new InvalidOperationException("no block");
        var attend = block.GetType().GetMethod("ComputeAttention", Private) ?? throw new InvalidOperationException("ComputeAttention not found");

        var shape = new[] { 5, 8 };
        var output = (Tensor<double>)(attend.Invoke(block, new object[] { Sine(shape, 0.6, 0.2), Sine(shape, 0.6, 0.9), Sine(shape, 0.6, 1.6), 5 })
            ?? throw new InvalidOperationException("null output"));

        // torch: q, k, v [5, 8] split into 4 heads of 2, F.scaled_dot_product_attention, heads concatenated.
        double[] expected =
        {
            0.51034804973522507, 0.53810066886454255, 0.29402761885499001, -0.1167506796839109, -0.47641203410083305, -0.55525009941851633, -0.3496425335839321, 0.049821891031160574,
            0.50814286659912844, 0.53943950955145881, 0.29624130552930694, -0.11427215079668797, -0.47333515015339955, -0.55613462871027786, -0.35120128454180916, 0.047890059721627361,
            0.50580476252921391, 0.54082403772077736, 0.29754765135110051, -0.11279546341624438, -0.47015251301375344, -0.55701750160574437, -0.35200973812907882, 0.04686946840161909,
            0.50347158293421979, 0.54217165042793991, 0.29787615723240318, -0.11240270110517794, -0.4670548299933836, -0.5578462606496849, -0.35202358372312609, 0.046817628832619224,
            0.50128544693886956, 0.54340311178936174, 0.29720698921420452, -0.11311815804626336, -0.46423240437793684, -0.55857419583237378, -0.35123947580305093, 0.04774077353218497,
        };
        var actual = output.ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }

    [Fact]
    public void TabTransformer_LayerNormalizesTheContinuousFeatures()
    {
        // MLP(LayerNorm(x)) (Huang et al. 2020, sec. 2) is unchanged by a per-row affine map of x with a positive
        // scale (up to LayerNorm's eps, about 1e-5 here); MLP(x) is not.
        var model = new TabTransformerRegression<double>(6, 1);
        var x = Sine(new[] { 8, 6 }, 1.0, 1.1);
        var shifted = new Tensor<double>(new[] { 8, 6 });
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 6; c++)
                shifted[r, c] = 3.0 * x[r, c] + (r - 2.5);

        var a = model.Predict(x, null).ToArray();
        var b = model.Predict(shifted, null).ToArray();
        for (int i = 0; i < a.Length; i++) Assert.Equal(a[i], b[i], 3);
    }

    [Fact]
    public void GfluLayer_MatchesThePaperRecurrence_AndHasNoSelectorParameters()
    {
        var layer = new GandalfGFLULayer<double>(3, 2);

        // 2 stages x (3 mask logits + Linear(3 -> 6) + Linear(3 -> 3)); the constant GLU selectors used to add 2 x 18.
        Assert.Equal(2 * (3 + 18 + 6 + 9 + 3), layer.ParameterCount);

        var masks = (Tensor<double>[])Field(layer, "_maskLogits");
        var inTransform = (FullyConnectedLayer<double>[])Field(layer, "_inTransform");
        var gateTransform = (FullyConnectedLayer<double>[])Field(layer, "_gateTransform");
        for (int s = 0; s < 2; s++)
        {
            var logits = SineVector(3, 0.5, 0.3 + s);
            for (int f = 0; f < 3; f++) masks[s][f] = logits[f];
            inTransform[s].SetParameters(Vector<double>.Concatenate(new List<Vector<double>> { SineVector(18, 0.4, 1.0 + s), SineVector(6, 0.1, 2.0 + s) }));
            gateTransform[s].SetParameters(Vector<double>.Concatenate(new List<Vector<double>> { SineVector(9, 0.4, 3.0 + s), SineVector(3, 0.1, 4.0 + s) }));
        }

        var y = layer.Forward(Sine(new[] { 2, 3 }, 1.0, 0.5)).ToArray();

        // torch: h <- g * (z[:, :F] * sigmoid(z[:, F:])) + (1 - g) * h, z = (h * softmax(m)) W' + b, g = sigmoid((h * softmax(m)) Wg' + bg)
        double[] expected = { 0.21058532328198729, 0.18127824654060773, 0.21165305412694013, 0.10097369788671048, -0.088589164260988104, -0.29104716583464585 };
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], y[i], 12);
    }

    [Fact]
    public void TabNetEncoder_ParameterVectorHoldsOnlyItsComponents()
    {
        var layer = new TabNetEncoderLayer<double>(6, 8, 8, 3);
        long components = ((ILayer<double>)Field(layer, "_inputBatchNorm")).ParameterCount
            + ((ILayer<double>)Field(layer, "_initialFeatureTransformer")).ParameterCount
            + ((Array)Field(layer, "_attentiveTransformers")).Cast<ILayer<double>>().Sum(l => l.ParameterCount)
            + ((Array)Field(layer, "_stepFeatureTransformers")).Cast<ILayer<double>>().Sum(l => l.ParameterCount);

        // The constant decision/attention selectors (16 x 8 each here) used to sit in front of these.
        Assert.Equal(components, layer.ParameterCount);
    }

    [Fact]
    public void TabM_SetParameters_RoundTripsTheHead()
    {
        var model = new TabMRegression<double>(6, 1);
        int count = checked((int)model.ParameterCount);
        var values = SineVector(count, 0.1, 0.3);

        model.SetParameters(values);

        Assert.Equal(values.ToArray(), model.GetParameters().ToArray());
    }

    [Fact]
    public void GandalfRegression_IsTheGfluStackWithALinearHead()
    {
        var model = new GANDALFRegression<double>(4, 1);
        var gflu = (GandalfGFLULayer<double>)Field(model, "_gflu");
        var head = (FullyConnectedLayer<double>)Field(model, "_regressionHead");
        var x = Sine(new[] { 5, 4 }, 1.0, 1.1);

        var expected = head.Forward(gflu.Forward(x)).ToArray();
        var actual = model.Predict(x).ToArray();

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }
}
