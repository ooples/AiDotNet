using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.FrontEnd;
using AiDotNet.Training;

/// <summary>
/// Pheme text-to-semantic stage only. The production T5 scores a teacher-forced token sequence.
/// Neither the acoustic stage nor the codec participates. This row cannot establish full-model parity.
/// </summary>
internal sealed class PhemeBench : IBenchmarkModel
{
    private const int Length = 16;
    private const int SemanticStart = 11; // Five reserved IDs, then six punctuation symbols before "0".
    private const int SemanticCount = 1024;
    private static readonly int Vocabulary = 5 + LibriTtsPhonemeTable.Symbols.Length + SemanticCount;
    private readonly T5Seq2Seq<float> _model;
    private readonly Random _random;
    private readonly IReadOnlyList<Tensor<float>> _parameters;
    private readonly IGradientBasedOptimizer<float, Tensor<float>, Tensor<float>> _optimizer = PilotWeights.Sgd(1e-4);
    private readonly int _seed;
    private int _batch;
    private (Tensor<float> Input, Tensor<float> Label) _current;
    private Tensor<float>? _text;
    private Tensor<float>? _decoder;
    private int[]? _labels;

    // Production PhemeOptions defaults, with dropout disabled on both sides of this deterministic replay.
    public PhemeBench(int seed) : this(seed, new PhemeOptions()) { }

    internal PhemeBench(int seed, PhemeOptions options)
    {
        _seed = seed;
        _random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var layers = new List<LayerBase<float>>();
        var config = new T5Configuration(Vocabulary, options.TextModelDim, options.TextFeedForwardDim,
            options.TextKeyValueDim, options.NumHeads, options.NumEncoderLayers, options.NumDecoderLayers, Dropout: 0);
        _model = new T5Seq2Seq<float>(AiDotNetEngine.Current, layers, config);
        _model.LoadHuggingFaceWeights((name, shape) =>
            name.EndsWith("layer_norm.weight", StringComparison.Ordinal)
                ? Enumerable.Repeat(1.0, shape[0]).ToArray()
                : PilotWeights.Values(seed, name, shape));
        _parameters = TapeTrainingStep<float>.CollectParameters(layers, structureVersion: -1);
        ParameterCount = _parameters.Sum(t => (long)t.Length);
        if (ParameterCount != T5Seq2Seq<float>.ParameterCount(config))
            throw new InvalidOperationException("Pheme's trainable T5 tensors do not cover the configured stage.");
    }

    public long ParameterCount { get; }
    public bool ReportsGradientTime => false;
    public double? LastLoss { get; private set; }
    internal Tensor<float>? LastLogits { get; private set; }

    public (Tensor<float> Input, Tensor<float> Label) CurrentBatch
    {
        get => _current;
        set
        {
            if (value.Input.Rank != 2 || value.Input.Shape[0] != 1 || value.Input.Shape[1] != 2 * Length
                || value.Label.Rank != 2 || value.Label.Shape[0] != 1 || value.Label.Shape[1] != Length)
                throw new ArgumentException("Pheme requires a single packed [1,32] input and [1,16] target.");
            var packed = value.Input.ToArray();
            var targets = value.Label.ToArray();
            if (packed[Length] != 0 || !packed.AsSpan(Length + 1).SequenceEqual(targets.AsSpan(0, Length - 1)))
                throw new ArgumentException("The packed decoder tokens must be the labels shifted right.");
            _text = new Tensor<float>(packed[..Length], new[] { Length });
            _decoder = new Tensor<float>(packed[Length..], new[] { Length });
            _labels = Array.ConvertAll(targets, id => checked((int)id));
            _current = value;
        }
    }

    public void LoadSyntheticBatch(int batchSize)
    {
        if (batchSize != 1) throw new ArgumentOutOfRangeException(nameof(batchSize), "Pheme scores one sequence per call.");
        int offset = (_seed & 0xffff) + 29 * _batch++;
        var packed = new float[2 * Length];
        var labels = new float[Length];
        packed[0] = labels[0] = 1;  // begin
        packed[1] = labels[1] = 3;  // speaker 1
        for (int i = 2; i < Length - 1; i++)
        {
            packed[i] = Vocabulary - 1 - (offset + 7 * i) % 64;
            labels[i] = SemanticStart + (offset + 37 * i) % SemanticCount;
        }
        packed[Length - 1] = labels[Length - 1] = 2;
        // Match T5Seq2Seq.Loss: shift the targets right, with the padding ID in position zero.
        Array.Copy(labels, 0, packed, Length + 1, Length - 1);
        CurrentBatch = (new Tensor<float>(packed, new[] { 1, packed.Length }), new Tensor<float>(labels, new[] { 1, Length }));
    }

    public void Forward()
    {
        if (_text is null || _decoder is null) throw new InvalidOperationException("Load a batch first.");
        using var noGrad = new NoGradScope<float>();
        using var scope = TensorScope.Begin();
        var memory = _model.Encode(_text, training: false, _random);
        LastLogits = TensorScope.Detach(_model.Decode(_decoder, memory, training: false, _random));
    }

    public void Backward()
    {
        if (_text is null || _labels is null) throw new InvalidOperationException("Load a batch first.");
        var input = _text;
        var labels = _labels;
        LastLoss = TapeTrainingStepper<float>.EagerObjectiveStep(_parameters,
            () => _model.Loss(input, labels, training: true, _random), _optimizer, modelGradientClip: 1.0);
    }

    public void Step() { } // EagerObjectiveStep includes the benchmark's SGD update.
}
