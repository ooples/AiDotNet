using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.Training;

/// <summary>
/// Vevo's text-to-content-style stage on numeric token IDs. Times teacher-forced
/// logits and the stage's causal LM objective. No codec, waveforms or full-model receipt.
/// </summary>
internal sealed class VevoBench : IBenchmarkModel
{
    private const int Tokens = 16;
    private readonly VevoAutoregressive<float> _stage;
    private readonly GradientDescentOptimizer<float, Tensor<float>, Tensor<float>> _optimizer = PilotWeights.Sgd(1e-4);
    private readonly IReadOnlyList<Tensor<float>> _parameters;
    private Tensor<float>? _lastLogits;

    public VevoBench(int seed) : this(seed, new VevoOptions()) { }

    // Numerical tests can use the Vevo paper fixture's architecture. The matrix always constructs
    // the real 1920-wide, 12-layer stage, with the production vocabularies and all sixteen heads.
    internal VevoBench(int seed, VevoOptions options)
    {
        var layers = new List<LayerBase<float>>();
        _stage = new VevoAutoregressive<float>(AiDotNetEngine.Current, layers, options.PhoneVocabulary,
            options.ContentStyleCodes, options.TextArHidden, options.TextArIntermediate, options.TextArLayers,
            options.TextArHeads, new Random(seed));
        _stage.Load((name, shape) => name.EndsWith("norm.weight", StringComparison.Ordinal)
            ? Enumerable.Repeat(1.0, shape[0]).ToArray()
            : PilotWeights.Values(seed, name, shape));
        _parameters = TapeTrainingStep<float>.CollectParameters(layers);
        ParameterCount = _parameters.Sum(parameter => (long)parameter.Length);
    }

    public long ParameterCount { get; }
    public bool ReportsGradientTime => false;
    public double? LastLoss { get; private set; }
    private (Tensor<float> Input, Tensor<float> Label) _batch;
    private int[]? _source;
    private int[]? _target;

    public (Tensor<float> Input, Tensor<float> Label) CurrentBatch
    {
        get => _batch;
        set
        {
            if (value.Input.Rank != 2 || value.Input.Shape[0] != 1 || value.Input.Shape[1] != 2 * Tokens ||
                value.Label.Rank != 2 || value.Label.Shape[0] != 1 || value.Label.Shape[1] != Tokens)
                throw new ArgumentException("Vevo requires one [1,32] input and [1,16] label.");
            var packed = value.Input.ToArray();
            var labels = value.Label.ToArray();
            if (!packed.AsSpan(Tokens).SequenceEqual(labels))
                throw new ArgumentException("Teacher-forced output IDs must match the labels.");
            _source = Array.ConvertAll(packed[..Tokens], id => checked((int)id));
            _target = Array.ConvertAll(labels, id => checked((int)id));
            _batch = value;
        }
    }

    public void LoadSyntheticBatch(int batchSize)
    {
        if (batchSize != 1) throw new ArgumentOutOfRangeException(nameof(batchSize), "Vevo reads one sequence at a time.");
        var packed = new float[2 * Tokens];
        var labels = new float[Tokens];
        for (int i = 0; i < Tokens; i++)
        {
            packed[i] = (73 * i + 11) % _stage.InputVocabulary;
            packed[Tokens + i] = labels[i] = (481 * i + 7) % _stage.OutputVocabulary;
        }
        CurrentBatch = (new Tensor<float>(packed, new[] { 1, packed.Length }),
            new Tensor<float>(labels, new[] { 1, Tokens }));
    }

    public void Forward()
    {
        if (_source is null || _target is null) throw new InvalidOperationException("Load a batch first.");
        using var noGrad = new NoGradScope<float>();
        using var scope = TensorScope.Begin();
        _stage.Network.Training = false;
        _lastLogits = TensorScope.Detach(_stage.Logits(_source, _target));
    }

    public void Backward()
    {
        var source = _source ?? throw new InvalidOperationException("Load a batch first.");
        var target = _target ?? throw new InvalidOperationException("Load a batch first.");
        LastLoss = TapeTrainingStepper<float>.EagerObjectiveStep(_parameters,
            () => _stage.Loss(source, target, training: true), _optimizer, modelGradientClip: 1.0);
    }

    public void Step() { } // EagerObjectiveStep already performed the update.
    internal Tensor<float> LastLogits => _lastLogits ?? throw new InvalidOperationException("No prediction yet.");
}
