using AiDotNet.Attributes;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// The network of <c>TimeMoeForPrediction</c> (Time-MoE, <c>time_moe/models/modeling_time_moe.py</c>) as one layer: a
/// normalized context [B, L] to its normalized continuation [B, horizon].
/// </summary>
/// <remarks>
/// <para>
/// Each value (each group of <c>patchLength</c> values, the reference's <c>input_size</c>) is one token with a gated
/// embedding. The blocks are causal: rotary attention, then a mixture of the experts a router picks for the token,
/// weighted by their raw probabilities, plus a shared expert behind its own gate. One linear head per horizon length
/// (1, 8, 32 and 64 tokens) reads every position. A forecast uses the largest head that fits the steps still missing and
/// continues from its own output.
/// </para>
/// <para>
/// Which expert a token runs through is read back on the host, so a step of this network is not compiled.
/// </para>
/// </remarks>
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Input)]
[TensorLayout(TensorAxis.Batch, TensorAxis.Time, Direction = TensorLayoutDirection.Output)]
internal sealed partial class TimeMoENetwork<T> : PublishedForecastNetwork<T>, IShapeContract
{
    // The published configurations (Maple728/TimeMoE-*, config.json).
    private static readonly int[] HorizonLengths = { 1, 8, 32, 64 };
    private const double InitializerRange = 0.02;
    private const double NormEpsilon = 1e-6;
    private const double RotaryBase = 10000;
    private const double HuberDelta = 2.0;

    private readonly int _contextLength;
    private readonly int _horizon;
    private readonly int _patchLength;
    private readonly int _width;
    private readonly int _feedForward;
    private readonly int _heads;
    private readonly int _blocks;
    private readonly int _experts;
    private readonly int _activeExperts;
    private readonly double _dropout;

    public TimeMoENetwork([LayerState] int contextLength, [LayerState] int horizon, [LayerState] int patchLength,
        [LayerState] int width, [LayerState] int feedForward, [LayerState] int heads, [LayerState] int blocks,
        [LayerState] int experts, [LayerState] int activeExperts, [LayerState] double dropout)
        : base(new[] { contextLength }, new[] { horizon })
    {
        if (heads < 1 || width % heads != 0 || width / heads % 2 != 0)
            throw new ArgumentException(
                $"Time-MoE splits its width into heads of even width for the rotary positions; {width} over {heads} heads does not.", nameof(heads));
        if (activeExperts < 1 || activeExperts > experts || feedForward < activeExperts)
            throw new ArgumentOutOfRangeException(nameof(activeExperts), activeExperts,
                $"Time-MoE needs between 1 and {experts} active experts, and no more than its feed-forward width {feedForward}.");
        _contextLength = contextLength;
        _horizon = horizon;
        _patchLength = patchLength;
        _width = width;
        _feedForward = feedForward;
        _heads = heads;
        _blocks = blocks;
        _experts = experts;
        _activeExperts = activeExperts;
        _dropout = dropout;

        RegisterLinear("model.embed_layer.emb_layer", patchLength, width);
        RegisterLinear("model.embed_layer.gate_layer", patchLength, width);
        for (int i = 0; i < blocks; i++)
        {
            string block = $"model.layers.{i}.";
            foreach (string name in new[] { "q_proj", "k_proj", "v_proj" })
            {
                RegisterLinear(block + "self_attn." + name, width, width);
                Register(block + "self_attn." + name + ".bias", new Tensor<T>(new[] { width }));
            }

            RegisterLinear(block + "self_attn.o_proj", width, width);
            RegisterLinear(block + "ffn_layer.gate", width, experts);
            for (int e = 0; e < experts; e++) RegisterExpert($"{block}ffn_layer.experts.{e}", feedForward / activeExperts);
            RegisterExpert(block + "ffn_layer.shared_expert", feedForward);
            RegisterLinear(block + "ffn_layer.shared_expert_gate", width, 1);
            RegisterGain(block + "input_layernorm.weight");
            RegisterGain(block + "post_attention_layernorm.weight");
        }

        RegisterGain("model.norm.weight");
        for (int i = 0; i < HorizonLengths.Length; i++)
            RegisterLinear($"lm_heads.{i}.out_layer", width, HorizonLengths[i] * patchLength);
        CompleteConstruction();
    }

    private void RegisterLinear(string name, int inputs, int outputs) =>
        Register(name + ".weight", Normal(InitializerRange, outputs, inputs));

    // Kept as a row [1, width]: the reference's Trainer exempts only biases from weight decay (its norm is a class of its
    // own), and the optimizer here exempts vectors.
    private void RegisterGain(string name) => Register(name, Ones(1, _width));

    private void RegisterExpert(string name, int inner)
    {
        RegisterLinear(name + ".gate_proj", _width, inner);
        RegisterLinear(name + ".up_proj", _width, inner);
        RegisterLinear(name + ".down_proj", inner, _width);
    }

    private protected override PublishedForecastNetwork<T> Rebuild() => new TimeMoENetwork<T>(_contextLength, _horizon,
        _patchLength, _width, _feedForward, _heads, _blocks, _experts, _activeExperts, _dropout);

    /// <inheritdoc />
    public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank) => inputRank != 2 ? null : new[]
    {
        new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)),
        new OutputAxisContract(TensorAxis.Time, AxisRelation.Fixed(_horizon)),
    };

    /// <inheritdoc />
    protected override Tensor<T> ForwardTraced(Tensor<T> input) => Continue(input, _horizon);

    /// <summary>The next <paramref name="steps"/> values of each normalized series [B, L].</summary>
    internal Tensor<T> Continue(Tensor<T> input, int steps)
    {
        var tokens = Tokens(input);
        int batch = tokens.Shape[0], missing = (steps + _patchLength - 1) / _patchLength;
        var pieces = new List<Tensor<T>>();
        while (missing > 0)
        {
            int head = 0;
            while (head + 1 < HorizonLengths.Length && HorizonLengths[head + 1] <= missing) head++;
            var hidden = Hidden(tokens, out _);
            var last = Engine.TensorSlice(hidden, new[] { 0, hidden.Shape[1] - 1, 0 }, new[] { batch, 1, _width });
            int count = HorizonLengths[head];
            var next = Engine.Reshape(Linear(last, $"lm_heads.{head}.out_layer"), new[] { batch, count, _patchLength });
            pieces.Add(next);
            missing -= count;
            if (missing > 0) tokens = Engine.TensorConcatenate(new[] { tokens, next }, 1);
        }

        var joined = pieces.Count == 1 ? pieces[0] : Engine.TensorConcatenate(pieces.ToArray(), 1);
        var flat = Engine.Reshape(joined, new[] { batch, joined.Length / batch });
        return flat.Shape[1] == steps ? flat : Engine.TensorSlice(flat, new[] { 0, 0 }, new[] { batch, steps });
    }

    /// <summary>
    /// The training loss of the reference: every position of the series (context and target, normalized) predicts the
    /// tokens after it with every head; the Huber losses (delta 2) are averaged per head over the values that exist, then
    /// over the heads. The routers' load balance is added with <paramref name="balanceWeight"/>.
    /// </summary>
    internal Tensor<T> Loss(Tensor<T> context, Tensor<T> target, double balanceWeight)
    {
        // Whole tokens of context; the last token of the target may be incomplete and is masked beyond its end.
        double[] past = Tokens(context).Cast<double>().ToArray(), future = target.Cast<double>().ToArray();
        int batch = context.Shape[0], pastLength = past.Length / batch, horizon = future.Length / batch;
        int futureTokens = (horizon + _patchLength - 1) / _patchLength;
        int length = pastLength + futureTokens * _patchLength, known = pastLength + horizon;
        int positions = length / _patchLength - 1;
        var series = new double[batch * length];
        for (int b = 0; b < batch; b++)
        {
            Array.Copy(past, b * pastLength, series, b * length, pastLength);
            Array.Copy(future, b * horizon, series, b * length + pastLength, horizon);
        }

        var inputs = new double[batch * positions * _patchLength];
        for (int b = 0; b < batch; b++) Array.Copy(series, b * length, inputs, b * positions * _patchLength, positions * _patchLength);
        var hidden = Hidden(new Tensor<double>(inputs, new[] { batch, positions, _patchLength }).Cast<T>(), out var balance);

        Tensor<T>? total = null;
        for (int head = 0; head < HorizonLengths.Length; head++)
        {
            int span = HorizonLengths[head] * _patchLength;
            var labels = new double[batch * positions * span];
            var mask = new double[labels.Length];
            int count = 0;
            for (int b = 0; b < batch; b++)
                for (int s = 0; s < positions; s++)
                {
                    int first = (s + 1) * _patchLength, take = Math.Min(span, known - first), at = (b * positions + s) * span;
                    Array.Copy(series, b * length + first, labels, at, take);
                    for (int i = 0; i < take; i++) mask[at + i] = 1;
                    count += take;
                }

            var shape = new[] { batch, positions, span };
            var error = Engine.TensorAbs(Engine.TensorSubtract(Linear(hidden, $"lm_heads.{head}.out_layer"),
                new Tensor<double>(labels, shape).Cast<T>()));
            var squared = Engine.TensorMultiplyScalar(Engine.TensorMultiply(error, error), Number(0.5));
            var straight = Engine.TensorMultiplyScalar(Engine.TensorAddScalar(error, Number(-0.5 * HuberDelta)), Number(HuberDelta));
            var huber = Engine.TensorWhere(Engine.TensorGreaterThan(error, Number(HuberDelta)), straight, squared);
            var masked = Engine.TensorMultiply(huber, new Tensor<double>(mask, shape).Cast<T>());
            var mean = Engine.TensorMultiplyScalar(Sum(masked), Number(1.0 / ((double)count * HorizonLengths.Length)));
            total = total is null ? mean : Engine.TensorAdd(total, mean);
        }

        if (total is null) throw new InvalidOperationException("Time-MoE has no forecast head.");
        return balanceWeight == 0 ? total : Engine.TensorAdd(total, Engine.TensorMultiplyScalar(balance, Number(balanceWeight)));
    }

    private Tensor<T> Sum(Tensor<T> x) => Engine.ReduceSum(Engine.Reshape(x, new[] { 1, x.Length }), new[] { 1 }, false);

    // [B, L] to [B, L / patch, patch]; values that do not fill a token are dropped at the old end.
    private Tensor<T> Tokens(Tensor<T> input)
    {
        if (input.Rank != 2 || input.Shape[1] < _patchLength)
            throw new ArgumentException(
                $"Time-MoE's network reads a batch of contexts [batch, length] of at least {_patchLength} values; got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        int batch = input.Shape[0], length = input.Shape[1], rest = length % _patchLength;
        var whole = rest == 0 ? input : Engine.TensorSlice(input, new[] { 0, rest }, new[] { batch, length - rest });
        return Engine.Reshape(whole, new[] { batch, length / _patchLength, _patchLength });
    }

    /// <summary>
    /// The normalized states [B, S, width] of the tokens [B, S, patch], and the routers' load balance [1]
    /// (<c>load_balancing_loss_func</c>): over the tokens of all blocks together, the number of experts times the sum over
    /// the experts of the share of tokens sent there times the mean probability.
    /// </summary>
    private Tensor<T> Hidden(Tensor<T> tokens, out Tensor<T> balance)
    {
        int length = tokens.Shape[1], headWidth = _width / _heads;
        var rotary = RotaryTables(length, headWidth, RotaryBase);
        var causal = CausalBias(length);
        var x = Engine.TensorMultiply(Engine.Swish(Linear(tokens, "model.embed_layer.gate_layer")),
            Linear(tokens, "model.embed_layer.emb_layer"));
        var probabilities = new List<Tensor<T>>(_blocks);
        var routed = new double[_experts];
        for (int i = 0; i < _blocks; i++)
        {
            string block = $"model.layers.{i}.";
            x = Engine.TensorAdd(x, Attention(RmsNorm(x, block + "input_layernorm.weight", NormEpsilon), block + "self_attn", rotary, causal));
            x = Engine.TensorAdd(x, Experts(RmsNorm(x, block + "post_attention_layernorm.weight", NormEpsilon), block + "ffn_layer", probabilities, routed));
        }

        double rows = (double)_blocks * tokens.Shape[0] * length;
        for (int e = 0; e < _experts; e++) routed[e] *= _experts / (rows * rows);
        var all = probabilities.Count == 1 ? probabilities[0] : Engine.TensorConcatenate(probabilities.ToArray(), 0);
        var shares = new Tensor<double>(routed, new[] { 1, _experts }).Cast<T>();
        balance = Sum(Engine.TensorMultiply(Engine.ReduceSum(all, new[] { 0 }, true), shares));
        return RmsNorm(x, "model.norm.weight", NormEpsilon);
    }

    private Tensor<T> Attention(Tensor<T> x, string name, (Tensor<T> Cos, Tensor<T> Sin) rotary, Tensor<T> causal)
    {
        int batch = x.Shape[0], length = x.Shape[1], headWidth = _width / _heads;
        return Linear(Attend(
            Rotate(Heads(Linear(x, name + ".q_proj"), batch, length, _heads, headWidth), rotary),
            Rotate(Heads(Linear(x, name + ".k_proj"), batch, length, _heads, headWidth), rotary),
            Heads(Linear(x, name + ".v_proj"), batch, length, _heads, headWidth),
            1.0 / Math.Sqrt(headWidth), causal, _dropout), name + ".o_proj");
    }

    private Tensor<T> Expert(Tensor<T> x, string name) => Linear(
        Engine.TensorMultiply(Engine.Swish(Linear(x, name + ".gate_proj")), Linear(x, name + ".up_proj")), name + ".down_proj");

    // TimeMoeSparseExpertsLayer: every token runs only through its own experts.
    private Tensor<T> Experts(Tensor<T> x, string name, List<Tensor<T>> probabilities, double[] routed)
    {
        int rows = x.Length / _width;
        var tokens = Engine.Reshape(x, new[] { rows, _width });
        var probability = Engine.TensorSoftmax(Linear(tokens, name + ".gate"), axis: 1);
        probabilities.Add(probability);

        // The pairs (token, expert) grouped by expert, and where each token finds its own among them.
        double[] scores = probability.Cast<double>().ToArray();
        var members = new List<int>[_experts];
        for (int e = 0; e < _experts; e++) members[e] = new List<int>();
        var order = new int[_experts];
        var keys = new double[_experts];
        for (int n = 0; n < rows; n++)
        {
            for (int e = 0; e < _experts; e++)
            {
                order[e] = e;
                keys[e] = -scores[n * _experts + e];
            }

            Array.Sort(keys, order);
            for (int k = 0; k < _activeExperts; k++) members[order[k]].Add(n);
        }

        var outputs = new List<Tensor<T>>(_experts);
        var gathered = new int[rows * _activeExperts];
        var filled = new int[rows];
        Tensor<T>? idle = null;
        int offset = 0;
        for (int e = 0; e < _experts; e++)
        {
            string expert = $"{name}.experts.{e}";
            int count = members[e].Count;
            routed[e] += count;
            if (count == 0)
            {
                if (GradientTape<T>.Current is null) continue;
                // The reference still runs an expert without tokens, which gives its weights a zero gradient, not none:
                // the optimizer goes on decaying them.
                var unused = Engine.TensorMultiplyScalar(
                    Sum(Expert(Engine.TensorSlice(tokens, new[] { 0, 0 }, new[] { 1, _width }), expert)), NumOps.Zero);
                idle = idle is null ? unused : Engine.TensorAdd(idle, unused);
                continue;
            }

            int[] own = members[e].ToArray();
            var weights = Engine.TensorIndexSelect(Engine.Reshape(probability, new[] { rows * _experts, 1 }),
                Index(own.Select(n => n * _experts + e).ToArray()), 0);
            outputs.Add(Engine.TensorMultiply(Expert(Engine.TensorIndexSelect(tokens, Index(own), 0), expert),
                Engine.TensorBroadcastTo(weights, new[] { count, _width })));
            for (int i = 0; i < count; i++) gathered[own[i] * _activeExperts + filled[own[i]]++] = offset + i;
            offset += count;
        }

        var pairs = outputs.Count == 1 ? outputs[0] : Engine.TensorConcatenate(outputs.ToArray(), 0);
        var mixed = Engine.ReduceSum(
            Engine.Reshape(Engine.TensorIndexSelect(pairs, Index(gathered), 0), new[] { rows, _activeExperts, _width }), new[] { 1 }, false);
        var shared = Engine.TensorMultiply(Expert(tokens, name + ".shared_expert"), Engine.TensorBroadcastTo(
            Engine.Sigmoid(Linear(tokens, name + ".shared_expert_gate")), new[] { rows, _width }));
        var sum = Engine.TensorAdd(mixed, shared);
        if (idle is not null)
            sum = Engine.TensorAdd(sum, Engine.TensorBroadcastTo(Engine.Reshape(idle, new[] { 1, 1 }), new[] { rows, _width }));
        return Engine.Reshape(sum, x.Shape.ToArray());
    }

    private static Tensor<int> Index(int[] values) => new(new[] { values.Length }, new Vector<int>(values));
}
