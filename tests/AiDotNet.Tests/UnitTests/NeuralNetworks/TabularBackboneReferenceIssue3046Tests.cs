using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Issue #3046: tabular backbones checked against the papers' formulas, with expected values from PyTorch 2.x
/// (float64): <c>F.scaled_dot_product_attention</c> on SAINT's concatenated rows and on TabDPT's split heads, and the
/// GFLU of GANDALF (Joseph and Raj 2022; pytorch_tabular GatedFeatureLearningUnit, issue #3101).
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
    public void TabDptAttention_SplitsIntoNumHeads()
    {
        var model = new TabDPTRegression<double>(6, 1, new AiDotNet.Models.Options.TabDPTOptions<double> { EmbeddingDimension = 8, NumHeads = 4 });
        var blocks = (Array)Field(model, "_transformerBlocks");
        var block = blocks.GetValue(0) ?? throw new InvalidOperationException("no block");
        var attend = block.GetType().GetMethod("ComputeAttention", Private) ?? throw new InvalidOperationException("ComputeAttention not found");

        var shape = new[] { 5, 8 };
        var output = (Tensor<double>)(attend.Invoke(block, new object[] { Sine(shape, 0.6, 0.2), Sine(shape, 0.6, 0.9), Sine(shape, 0.6, 1.6), 1, 5 })
            ?? throw new InvalidOperationException("null output"));

        // One row of 5 tokens (batch 1, sequence 5): attention stays within a row.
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
        // LayerNorm epsilon perturbs the result. Compare the error directly across rounding boundaries.
        Assert.Equal(a.Length, b.Length);
        for (int i = 0; i < a.Length; i++) Assert.InRange(Math.Abs(a[i] - b[i]), 0.0, 5e-4);
    }

    // Issue #3101: the published GFLU (pytorch_tabular 1.2.0 GatedFeatureLearningUnit with t_softmax), float64,
    // masks M[d] = 0.5 sin(0.3 + d + G k), W_in[d] = 0.4 sin(1 + d + G k) [2F, 2F] + 0.1 sin(2 + d + G k),
    // W_out[d] = 0.4 sin(3 + d + G k) [F, 2F] + 0.1 sin(4 + d + G k), x = sin(0.5 + G k) [2, 3].
    private static GandalfGFLULayer<double> ReferenceGflu()
    {
        var layer = new GandalfGFLULayer<double>(3, 2);
        var masks = (Tensor<double>[])Field(layer, "_maskLogits");
        var inTransform = (DenseLayer<double>[])Field(layer, "_inTransform");
        var outTransform = (DenseLayer<double>[])Field(layer, "_outTransform");
        for (int s = 0; s < 2; s++)
        {
            var logits = SineVector(3, 0.5, 0.3 + s);
            for (int f = 0; f < 3; f++) masks[s][f] = logits[f];
            inTransform[s].SetParameters(Vector<double>.Concatenate(new List<Vector<double>> { Transposed(SineVector(36, 0.4, 1.0 + s), 6), SineVector(6, 0.1, 2.0 + s) }));
            outTransform[s].SetParameters(Vector<double>.Concatenate(new List<Vector<double>> { Transposed(SineVector(18, 0.4, 3.0 + s), 3), SineVector(3, 0.1, 4.0 + s) }));
        }

        return layer;
    }

    // PyTorch stores a linear layer's weights as [outputs, inputs], this library as [inputs, outputs].
    private static Vector<double> Transposed(Vector<double> weights, int outputs)
    {
        int inputs = weights.Length / outputs;
        var result = new Vector<double>(weights.Length);
        for (int o = 0; o < outputs; o++)
            for (int i = 0; i < inputs; i++) result[i * outputs + o] = weights[o * inputs + i];
        return result;
    }

    private static void SetSparsity(GandalfGFLULayer<double> layer, double t0, double t1)
    {
        var t = (Tensor<double>)Field(layer, "_sparsity");
        t[0] = t0;
        t[1] = t1;
    }

    [Fact]
    public void GfluLayer_HasThePublishedParameters()
    {
        // 2 stages x (W_in 6x6 + 6, W_out 3x6 + 3, 3 mask logits) + 2 sparsities t; pytorch_tabular counts 134.
        Assert.Equal(134, new GandalfGFLULayer<double>(3, 2).ParameterCount);
        // The issue's 4-feature, 2-stage unit: 226 in pytorch_tabular.
        Assert.Equal(226, new GandalfGFLULayer<double>(4, 2).ParameterCount);
    }

    [Fact]
    public void GfluLayer_MatchesPytorchTabular()
    {
        var layer = ReferenceGflu();
        var x = Sine(new[] { 2, 3 }, 1.0, 0.5);

        SetSparsity(layer, 0.4, 0.7);
        var y = layer.Forward(x).ToArray();
        double[] expected = { 0.23135554944466352, -0.3087758747437209, 0.23485972988295784, -0.20824793364522637, 0.01801566742393608, -0.19311118526535467 };
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], y[i], 12);

        // A negative t is used as relu(t) = 0, which keeps only the largest mask logit.
        SetSparsity(layer, -0.2, 0.05);
        y = layer.Forward(x).ToArray();
        double[] clamped = { 0.23894960864141015, -0.28002910133378633, 0.23245273481955464, -0.2159858587938947, 0.023688476476694507, -0.22135822678445022 };
        for (int i = 0; i < clamped.Length; i++) Assert.Equal(clamped[i], y[i], 12);
    }

    [Fact]
    public void GfluLayer_InitialSparsityMatchesRSoftmaxCalculateT()
    {
        // pytorch_tabular RSoftmax.calculate_t(M, r = 0.3) for the two sine mask rows above.
        Assert.Equal(0.1657364516216293, GandalfGFLULayer<double>.InitialSparsity(SineVector(3, 0.5, 0.3).ToArray(), 0.3), 12);
        Assert.Equal(0.15109211101169673, GandalfGFLULayer<double>.InitialSparsity(SineVector(3, 0.5, 1.3).ToArray(), 0.3), 12);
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
    public void TabNetEncoder_InferenceMatchesTrainingOnceTheAveragesSettle()
    {
        // Every step normalizes its own input, so on one repeated batch the running averages reach that batch's statistics
        // and inference repeats the training output (up to the n / (n - 1) variance of torch's BatchNorm1d). One
        // normalization for all steps averages over differently masked inputs and never gets there.
        var layer = new TabNetEncoderLayer<double>(6, 8, 8, 3, virtualBatchSize: 2048, momentum: 0.5);
        var x = Sine(new[] { 2048, 6 }, 1.0, 0.4);
        layer.SetTrainingMode(true);
        double[] trained = [];
        for (int i = 0; i < 60; i++) trained = layer.Forward(x).ToArray();
        layer.SetTrainingMode(false);
        var inferred = layer.Forward(x).ToArray();

        double difference = trained.Zip(inferred, (a, b) => Math.Abs(a - b)).Sum();
        Assert.True(difference < 0.02 * trained.Sum(Math.Abs), $"difference {difference} of {trained.Sum(Math.Abs)}");
    }

    [Fact]
    public void TabNetEncoder_StepsShareWeightsAndNotNormalization()
    {
        var layer = new TabNetEncoderLayer<double>(6, 8, 8, 3);
        var first = (FeatureTransformerLayer<double>)Field(layer, "_initialFeatureTransformer");

        foreach (FeatureTransformerLayer<double> step in (Array)Field(layer, "_stepFeatureTransformers"))
        {
            Assert.Same(first.SharedFCLayers[0], step.SharedFCLayers[0]);
            Assert.NotSame(first.SharedBNLayers[0], step.SharedBNLayers[0]);
        }
    }

    [Fact]
    public void TabNetEncoder_FileWithoutStepNormalizationKeepsItsLayout()
    {
        var current = new TabNetEncoderLayer<double>(6, 8, 8, 3);
        var metadata = current.GetMetadata().ToDictionary(p => p.Key, p => (object)p.Value);
        var restored = AiDotNet.Helpers.DeserializationHelper.CreateLayerFromType<double>(
            "TabNetEncoderLayer`1", new[] { 6 }, new[] { 8 }, metadata);
        Assert.Equal(current.ParameterCount, restored.ParameterCount);

        metadata.Remove(TabNetEncoderLayer<double>.StepNormalizationKey);
        var older = (TabNetEncoderLayer<double>)AiDotNet.Helpers.DeserializationHelper.CreateLayerFromType<double>(
            "TabNetEncoderLayer`1", new[] { 6 }, new[] { 8 }, metadata);

        // Three steps with two shared blocks each had no gamma, beta, running mean and variance of width 2 * (8 + 8) of their own.
        Assert.Equal(current.ParameterCount - 3 * 2 * 4 * 32, older.ParameterCount);
        Assert.Equal("Shared", older.GetMetadata()[TabNetEncoderLayer<double>.StepNormalizationKey]);
    }

    [Theory]
    [InlineData("Shared", "Shared")]
    [InlineData("Separate", "Separate")]
    [InlineData("Separat", null)]
    public void TabNetStepNormalization_IsReadFromTheFileOrRefused(string marker, string? expected)
    {
        var metadata = new TabNetEncoderLayer<double>(6, 8, 8, 3).GetMetadata().ToDictionary(p => p.Key, p => (object)p.Value);
        metadata[TabNetEncoderLayer<double>.StepNormalizationKey] = marker;
        TabNetEncoderLayer<double> Restore() => (TabNetEncoderLayer<double>)AiDotNet.Helpers.DeserializationHelper.CreateLayerFromType<double>(
            "TabNetEncoderLayer`1", new[] { 6 }, new[] { 8 }, metadata);

        if (expected is null)
            Assert.Contains(marker, Assert.ThrowsAny<Exception>(() => Restore()).ToString());
        else
            Assert.Equal(expected, Restore().GetMetadata()[TabNetEncoderLayer<double>.StepNormalizationKey]);
    }

    [Fact]
    public void TabNetRegression_ParametersIncludeTheSharedWeights()
    {
        var model = new TabNetRegression<double>(4, 1);
        model.Predict(Sine(new[] { 3, 4 }, 1.0, 0.2));
        var values = SineVector(checked((int)model.ParameterCount), 0.1, 0.3);

        model.SetParameters(values);

        Assert.Equal(values.ToArray(), model.GetParameters().ToArray());
        var shared = ((List<FullyConnectedLayer<double>>)Field(model, "_sharedFCLayers"))[0].GetParameters().ToArray();
        Assert.Equal(values.ToArray().Skip(4 * 4).Take(shared.Length), shared);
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

    /// <summary>TabM (Gorishniy et al. 2024): random signs only on the first input scalings, 1 elsewhere, and weights within 1/sqrt(inputs).</summary>
    [Fact]
    public void TabM_StartsAsInThePaper()
    {
        var layers = (BatchEnsembleLayer<double>[])Field(new TabMEnsembleLayer<double>(5, new[] { 16, 16 }, 1, 8), "_ensembleLayers");

        var signs = layers[0].GetRVectors().ToArray();
        Assert.All(signs, sign => Assert.Equal(1.0, Math.Abs(sign)));
        Assert.Contains(-1.0, signs);
        Assert.Contains(1.0, signs);
        Assert.All(layers[1].GetRVectors().ToArray(), scale => Assert.Equal(1.0, scale));
        Assert.All(layers[0].GetSVectors().ToArray(), scale => Assert.Equal(1.0, scale));
        Assert.All(((Tensor<double>)Field(layers[0], "_weights")).ToArray(), w => Assert.InRange(Math.Abs(w), 0, 1 / Math.Sqrt(5)));
        Assert.Equal(new[] { 8, 16, 1 }, ((Tensor<double>)Field(layers[2], "_weights")).Shape.ToArray());
    }

    [Fact]
    public void TabM_EveryMemberUsesItsOwnScalingsBiasAndOutputWeights()
    {
        const int features = 3, hidden = 4, outputs = 2, members = 3, rows = 5;
        var layer = new TabMEnsembleLayer<double>(features, new[] { hidden }, outputs, members, rankInitScale: 0.3);
        var parts = (BatchEnsembleLayer<double>[])Field(layer, "_ensembleLayers");
        var r = parts[0].GetRVectors();
        var s = parts[0].GetSVectors();
        Tensor<double> w0 = (Tensor<double>)Field(parts[0], "_weights"), b0 = (Tensor<double>)Field(parts[0], "_bias");
        Tensor<double> w1 = (Tensor<double>)Field(parts[1], "_weights"), b1 = (Tensor<double>)Field(parts[1], "_bias");
        var x = Sine(new[] { rows, features }, 1.0, 1.1);

        var answers = layer.ForwardMembers(x);
        var mean = layer.Forward(x);

        Assert.Equal(new[] { rows * members, outputs }, answers.Shape.ToArray());
        for (int row = 0; row < rows; row++)
        {
            for (int o = 0; o < outputs; o++)
            {
                double sum = 0;
                for (int m = 0; m < members; m++)
                {
                    double answer = b1[m, o];
                    for (int h = 0; h < hidden; h++)
                    {
                        double unit = 0;
                        for (int f = 0; f < features; f++) unit += x[row, f] * r[m, f] * w0[f, h];
                        answer += Math.Max(0, (unit * s[m, h]) + b0[m, h]) * w1[m, h, o];
                    }

                    Assert.Equal(answer, answers[(row * members) + m, o], 10);
                    sum += answer;
                }

                Assert.Equal(sum / members, mean[row, o], 10);
            }
        }
    }

    /// <summary>With the weights of the authors' package every member answers as there (scripts/reference-fixtures/tabm_network.py).</summary>
    [Fact]
    public void TabM_MatchesTheAuthorsPackage()
    {
        var reference = JObject.Parse(File.ReadAllText(Path.Combine(
            AppContext.BaseDirectory, "UnitTests", "NeuralNetworks", "ReferenceData", "tabm_reference.json")));
        var layer = new TabMEnsembleLayer<double>(3, new[] { 6, 6 }, 2, 4);
        var parts = (BatchEnsembleLayer<double>[])Field(layer, "_ensembleLayers");

        void Copy(string name, Tensor<double> target, bool transposed = false)
        {
            var saved = reference["weights"]![name]!;
            double[] values = saved["values"]!.Select(value => (double)value).ToArray();
            var span = target.AsWritableSpan();
            Assert.Equal(span.Length, values.Length);
            int rows = (int)saved["shape"]![0]!, columns = values.Length / rows;
            for (int i = 0; i < values.Length; i++) span[transposed ? (i % columns * rows) + (i / columns) : i] = values[i];
        }

        for (int block = 0; block < 2; block++)
        {
            // PyTorch keeps [outputs, inputs]; the output layer is [members, inputs, outputs] in both.
            Copy($"backbone.blocks.{block}.0.weight", (Tensor<double>)Field(parts[block], "_weights"), transposed: true);
            Copy($"backbone.blocks.{block}.0.r", parts[block].GetRVectors());
            Copy($"backbone.blocks.{block}.0.s", parts[block].GetSVectors());
            Copy($"backbone.blocks.{block}.0.bias", (Tensor<double>)Field(parts[block], "_bias"));
        }

        Copy("output.weight", (Tensor<double>)Field(parts[2], "_weights"));
        Copy("output.bias", (Tensor<double>)Field(parts[2], "_bias"));

        var rowsIn = (JArray)reference["input"]!;
        var x = new Tensor<double>(new[] { rowsIn.Count, 3 });
        for (int row = 0; row < rowsIn.Count; row++)
        {
            for (int f = 0; f < 3; f++) x[row, f] = (double)rowsIn[row][f]!;
        }

        var answers = layer.ForwardMembers(x);
        for (int row = 0; row < rowsIn.Count; row++)
        {
            for (int m = 0; m < 4; m++)
            {
                for (int o = 0; o < 2; o++) Assert.Equal((double)reference["members"]![row]![m]![o]!, answers[(row * 4) + m, o], 12);
            }
        }
    }

    private static (double Rate, double Decay) TabMTraining(TabMNetwork<double> model)
    {
        var options = Assert.IsType<AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>>(
            model.ResolveTrainingOptimizer().GetOptions());
        return (options.InitialLearningRate, options.WeightDecay);
    }

    private static TabMNetwork<double> SmallTabM(TabMOptions<double>? options = null) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1),
        options);

    /// <summary>TabM.make and example.ipynb of yandex-research/tabm: 32 members, 3 blocks of 512, dropout 0.1, AdamW(2e-3, 3e-4).</summary>
    [Fact]
    public void TabM_DefaultsAreTheAuthors()
    {
        var options = new TabMOptions<double>();
        Assert.Equal(32, options.NumEnsembleMembers);
        Assert.Equal(new[] { 512, 512, 512 }, options.HiddenDimensions);
        Assert.Equal(0.1, options.DropoutRate);
        Assert.Equal((2e-3, 3e-4), TabMTraining(SmallTabM()));
        Assert.Equal((2e-3, 0.05), TabMTraining(SmallTabM(new TabMOptions<double> { WeightDecay = 0.05 })));
    }

    /// <summary>
    /// A file with other sizes than the defaults answers the same when a network made with the defaults opens it, and its copy
    /// too, also after more training.
    /// </summary>
    [Fact]
    public void TabM_AFileWithOtherSizesKeepsItsAnswersAndTraining()
    {
        var x = Sine(new[] { 8, 3 }, 1.0, 1.1);
        var y = Sine(new[] { 8, 1 }, 2.0, 0.7);
        var saved = SmallTabM(new TabMOptions<double>
        {
            NumEnsembleMembers = 4, HiddenDimensions = new[] { 8 }, DropoutRate = 0, WeightDecay = 0.01, Seed = 3,
        });
        saved.Train(x, y);
        double[] expected = saved.Predict(x).ToArray();

        var loaded = SmallTabM();
        loaded.Deserialize(saved.Serialize());
        Assert.Equal(expected, loaded.Predict(x).ToArray());
        Assert.Equal((2e-3, 0.01), TabMTraining(loaded));
        var copy = (TabMNetwork<double>)loaded.DeepCopy();
        Assert.Equal(expected, copy.Predict(x).ToArray());

        loaded.Train(x, y);
        copy.Train(x, y);
        Assert.NotEqual(expected, loaded.Predict(x).ToArray());
        Assert.Equal(loaded.Predict(x).ToArray(), copy.Predict(x).ToArray());
    }

    /// <summary>Older releases ignored these options, so a file of theirs is trained further with what they really used.</summary>
    [Fact]
    public void TabM_AnOlderFileKeepsWhatItWasTrainedWith()
    {
        var older = new TabMOptions<double> { NumEnsembleMembers = 4, UseFeatureEmbeddings = true, WeightDecay = 1e-5 };
        ((AiDotNet.Models.ISavedOptionsUpgrade)older).UpgradeSaved(new[] { "NumEnsembleMembers", "UseLayerNorm", "WeightDecay" });
        Assert.Equal((8, false, 0.01), (older.NumEnsembleMembers, older.UseFeatureEmbeddings, older.WeightDecay));

        var current = new TabMOptions<double> { NumEnsembleMembers = 4, UseFeatureEmbeddings = true, WeightDecay = 1e-5 };
        ((AiDotNet.Models.ISavedOptionsUpgrade)current).UpgradeSaved(new[] { "NumEnsembleMembers", "WeightDecay" });
        Assert.Equal((4, true, 1e-5), (current.NumEnsembleMembers, current.UseFeatureEmbeddings, current.WeightDecay));
    }

    [Fact]
    public void TabM_TrainsOnTheMeanOfTheMembersLosses()
    {
        const int members = 4, rows = 6;
        var model = new TabMNetwork<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1),
            new TabMOptions<double> { NumEnsembleMembers = members, HiddenDimensions = new[] { 8 }, DropoutRate = 0 });
        var x = Sine(new[] { rows, 3 }, 1.0, 1.1);
        var y = Sine(new[] { rows, 1 }, 2.0, 0.7);
        var answers = ((TabMEnsembleLayer<double>)model.Layers[0]).ForwardMembers(x);
        Assert.Equal(rows * members, answers.Shape[0]);
        double expected = 0;
        for (int row = 0; row < rows; row++)
            for (int m = 0; m < members; m++) expected += Math.Pow(answers[(row * members) + m, 0] - y[row, 0], 2) / (rows * members);

        model.Train(x, y);

        Assert.Equal(expected, model.GetLastLoss(), 9);
    }

    /// <summary>Layers saved before each member had its own output weights keep their layout, so their weights still fit.</summary>
    [Fact]
    public void TabM_LayersOfEarlierFilesKeepTheirSharedOutput()
    {
        var saved = new Dictionary<string, object> { ["OutputDim"] = "2", ["NumMembers"] = "3", ["HiddenDimensions"] = "4" };
        var earlier = (TabMEnsembleLayer<double>)DeserializationHelper.CreateLayerFromType<double>("TabMEnsembleLayer`1", new[] { 3 }, new[] { 2 }, saved);
        Assert.True(earlier.HasEarlierLayout);
        // Per layer: weights, one bias, and two scalings for each of the 3 members.
        Assert.Equal((12 + 4 + 9 + 12) + (8 + 2 + 12 + 6), earlier.ParameterCount);
        Assert.Equal("Shared", earlier.GetMetadata()["MemberOutputs"]);
        var x = Sine(new[] { 4, 3 }, 1.0, 1.1);
        var copy = (TabMEnsembleLayer<double>)earlier.Clone();
        Assert.True(copy.HasEarlierLayout);
        Assert.Equal(earlier.Forward(x).ToArray(), copy.Forward(x).ToArray());

        var current = new TabMEnsembleLayer<double>(3, new[] { 4 }, 2, 3, featureEmbeddingDimension: 2);
        var again = (TabMEnsembleLayer<double>)DeserializationHelper.CreateLayerFromType<double>("TabMEnsembleLayer`1", new[] { 3 }, new[] { 2 },
            current.GetMetadata().ToDictionary(pair => pair.Key, pair => (object)pair.Value));
        Assert.False(again.HasEarlierLayout);
        Assert.Equal(current.ParameterCount, again.ParameterCount);
    }
}
