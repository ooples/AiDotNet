using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// The network of GPT4TS (Zhou et al. 2023, "One Fits All: Power General Time Series Analysis by Pretrained LM"):
/// overlapping patches of a window, a linear embedding, the first layers of GPT-2, and a linear head for the task; from
/// [B, context, features] to [B, outputs, 1].
/// </summary>
/// <remarks>
/// <para>
/// The paper (Sec. 3) takes its patches from PatchTST and its backbone from GPT-2. As in PatchTST (Nie et al. 2023, Sec. 3.1;
/// yuqinie98/PatchTST, Apache-2.0) the window is extended by repeating its last value <c>stride</c> times before it is cut,
/// and the head is one linear layer over the flattened outputs. The other tasks use the heads of PatchTST in the Time
/// Series Library (thuml, MIT): a reconstruction is a head as long as the window, for each feature on its own, and a
/// classifier reads the flattened outputs of all features, each patched and encoded on its own.
/// </para>
/// <para>
/// GPT-2 is transformers' GPT2Model (Apache-2.0): learned positions, dropout, pre-norm blocks of causal attention and a
/// tanh-approximated GELU feed-forward of four times the width, a final layer norm, and its initialization (normal with
/// deviation 0.02, residual projections divided by sqrt(2 · layers)). Its token table, which patches never read, and the
/// positions beyond the patch count are left out.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, TensorAxis.Features, Direction = TensorLayoutDirection.Output)]
internal sealed partial class Gpt4TsNetwork<T> : PublishedNetworkLayer<T>, IShapeContract
{
    private const double InitialDeviation = 0.02;

    private readonly int _contextLength;
    private readonly int _features;
    private readonly int _patchLength;
    private readonly int _stride;
    private readonly int _hiddenDimension;
    private readonly int _numLayers;
    private readonly int _numHeads;
    private readonly int _outputs;
    private readonly double _dropout;

    /// <param name="contextLength">Steps of the window.</param>
    /// <param name="features">Features the head reads together; 1 except when classifying.</param>
    /// <param name="patchLength">Steps per patch.</param>
    /// <param name="stride">Steps between patch starts.</param>
    /// <param name="hiddenDimension">GPT-2's width.</param>
    /// <param name="numLayers">GPT-2's blocks.</param>
    /// <param name="numHeads">GPT-2's attention heads.</param>
    /// <param name="outputs">Values the head returns: the horizon, the classes, or the window's steps.</param>
    /// <param name="dropout">GPT-2's embedding, attention and residual dropout.</param>
    public Gpt4TsNetwork([LayerState] int contextLength, [LayerState] int features, [LayerState] int patchLength,
        [LayerState] int stride, [LayerState] int hiddenDimension, [LayerState] int numLayers, [LayerState] int numHeads,
        [LayerState] int outputs, [LayerState] double dropout)
        : base(new[] { contextLength, features }, new[] { outputs, 1 })
    {
        if (numHeads < 1 || hiddenDimension % numHeads != 0)
            throw new ArgumentException($"GPT-2 splits its width into heads; {hiddenDimension} does not divide into {numHeads}.", nameof(numHeads));
        if (patchLength < 1 || patchLength > contextLength)
            throw new ArgumentOutOfRangeException(nameof(patchLength), patchLength, "A patch must fit in the context.");
        if (stride < 1) throw new ArgumentOutOfRangeException(nameof(stride));

        _contextLength = contextLength;
        _features = features;
        _patchLength = patchLength;
        _stride = stride;
        _hiddenDimension = hiddenDimension;
        _numLayers = numLayers;
        _numHeads = numHeads;
        _outputs = outputs;
        _dropout = dropout;

        int tokens = Tokens;
        RegisterLinear("patch_embedding", patchLength, hiddenDimension);
        Register("gpt2.wpe.weight", Gaussian(new[] { tokens, hiddenDimension }, InitialDeviation));
        double residualDeviation = InitialDeviation / Math.Sqrt(2.0 * numLayers);
        for (int i = 0; i < numLayers; i++)
        {
            string block = $"gpt2.h.{i}.";
            RegisterLayerNorm(block + "ln_1", hiddenDimension);
            RegisterProjection(block + "attn.c_attn", hiddenDimension, 3 * hiddenDimension, InitialDeviation);
            RegisterProjection(block + "attn.c_proj", hiddenDimension, hiddenDimension, residualDeviation);
            RegisterLayerNorm(block + "ln_2", hiddenDimension);
            RegisterProjection(block + "mlp.c_fc", hiddenDimension, 4 * hiddenDimension, InitialDeviation);
            RegisterProjection(block + "mlp.c_proj", 4 * hiddenDimension, hiddenDimension, residualDeviation);
        }
        RegisterLayerNorm("gpt2.ln_f", hiddenDimension);

        RegisterLinear("head", features * tokens * hiddenDimension, outputs);
        NoteConstructorInitialization();
    }

    /// <summary>The patches, one of them from the padding.</summary>
    private int Tokens => ((_contextLength - _patchLength) / _stride) + 2;

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
    {
        if (inputRank != 3) return null;
        return new[]
        {
            new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
            new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(_outputs)),
            new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(1)),
        };
    }

    /// <summary>
    /// The attention and feed-forward weights of GPT-2, which the paper keeps fixed; its layer norms and positions train
    /// (Zhou et al. 2023, Sec. 3).
    /// </summary>
    internal IEnumerable<Tensor<T>> FrozenBackboneTensors() => NamedTensors
        .Where(entry => entry.Name.Contains(".attn.") || entry.Name.Contains(".mlp."))
        .Select(entry => entry.Tensor);

    /// <inheritdoc />
    private protected override PublishedNetworkLayer<T> CreateTwin() => new Gpt4TsNetwork<T>(_contextLength, _features, _patchLength,
        _stride, _hiddenDimension, _numLayers, _numHeads, _outputs, _dropout);

    // transformers' Conv1D: an [in, out] weight and a bias that starts at zero.
    private void RegisterProjection(string name, int inputs, int outputs, double deviation)
    {
        Register(name + ".weight", Gaussian(new[] { inputs, outputs }, deviation));
        Register(name + ".bias", Filled(new[] { outputs }, 0.0));
    }

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        if (input.Rank != 3 || input.Shape[1] != _contextLength || input.Shape[2] != _features)
            throw new ArgumentException(
                $"GPT4TS expects [batch, {_contextLength}, {_features}]; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        int batch = input.Shape[0], tokens = Tokens;

        var hidden = Backbone(Linear(Patches(input), "patch_embedding"));
        return Engine.Reshape(Linear(Engine.Reshape(hidden, new[] { batch, _features * tokens * _hiddenDimension }), "head"),
            new[] { batch, _outputs, 1 });
    }

    // [B, L, F] to [B * F, patches, patchLength]: each feature on a row, its last step repeated stride times, then a patch
    // every stride steps.
    private Tensor<T> Patches(Tensor<T> input)
    {
        int batch = input.Shape[0], tokens = Tokens;
        var steps = new int[tokens * _patchLength];
        for (int i = 0; i < steps.Length; i++)
            steps[i] = Math.Min(_contextLength - 1, ((i / _patchLength) * _stride) + (i % _patchLength));
        var gathered = Engine.TensorIndexSelect(input, new Tensor<int>(new[] { steps.Length }, new Vector<int>(steps)), 1);
        if (_features > 1) gathered = Engine.TensorPermute(gathered, new[] { 0, 2, 1 });
        return Engine.Reshape(gathered, new[] { batch * _features, tokens, _patchLength });
    }

    private Tensor<T> Backbone(Tensor<T> embedded)
    {
        int tokens = embedded.Shape[1];
        var positions = Engine.Reshape(Weight("gpt2.wpe.weight"), new[] { 1, tokens, _hiddenDimension });
        var x = Drop(Engine.TensorAdd(embedded, Engine.TensorBroadcastTo(positions, embedded.Shape.ToArray())), _dropout);
        var mask = CausalMask(tokens);
        for (int i = 0; i < _numLayers; i++)
        {
            string block = $"gpt2.h.{i}.";
            var projected = Project(LayerNormalize(x, block + "ln_1"), block + "attn.c_attn");
            Tensor<T> Part(int index) => Engine.TensorSlice(projected, new[] { 0, 0, index * _hiddenDimension }, embedded.Shape.ToArray());
            var attended = Attend(Part(0), Part(1), Part(2), _numHeads, mask, _dropout);
            x = Engine.TensorAdd(x, Drop(Project(attended, block + "attn.c_proj"), _dropout));
            var expanded = TanhGelu(Project(LayerNormalize(x, block + "ln_2"), block + "mlp.c_fc"));
            x = Engine.TensorAdd(x, Drop(Project(expanded, block + "mlp.c_proj"), _dropout));
        }
        return LayerNormalize(x, "gpt2.ln_f");
    }

    private Tensor<T> Project(Tensor<T> x, string name) => Affine(x, Weight(name + ".weight"), Weight(name + ".bias"));

    // GPT-2's gelu_new: 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))).
    private Tensor<T> TanhGelu(Tensor<T> x)
    {
        var cube = Engine.TensorMultiply(Engine.TensorMultiply(x, x), x);
        var argument = Engine.TensorMultiplyScalar(
            Engine.TensorAdd(x, Engine.TensorMultiplyScalar(cube, Ops.FromDouble(0.044715))), Ops.FromDouble(Math.Sqrt(2.0 / Math.PI)));
        return Engine.TensorMultiply(Engine.TensorMultiplyScalar(x, Ops.FromDouble(0.5)),
            Engine.TensorAddScalar(Engine.TensorTanh(argument), Ops.One));
    }

    // Minus infinity above the diagonal: a token reads itself and those before it.
    private static Tensor<T> CausalMask(int tokens)
    {
        var values = new double[tokens * tokens];
        for (int row = 0; row < tokens; row++)
            for (int column = row + 1; column < tokens; column++)
                values[(row * tokens) + column] = double.NegativeInfinity;
        return FromValues(values, 1, tokens, tokens);
    }
}
