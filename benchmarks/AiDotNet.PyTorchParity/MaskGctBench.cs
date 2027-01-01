using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.FlowDiffusion;
using AiDotNet.Training;

/// <summary>
/// MaskGCT duration stage only. A prompt of 16 aligned phone durations conditions 48 unknowns.
/// Inference runs the released four-step midpoint solver. Training fixes t=0.5 and the prompt
/// length to compare the same flow-matching objective in both frameworks. AdamW uses the
/// configured peak rate directly, without scheduling or gradient clipping.
/// </summary>
internal sealed class MaskGctBench : IBenchmarkModel
{
    private const int Phones = 64;
    private const int Prompt = 16;
    private readonly MaskGctDurationPredictor<float> _predictor;
    private readonly Tensor<float>[] _parameters;
    private readonly AdamWOptimizer<float, Tensor<float>, Tensor<float>> _optimizer;
    private readonly int _seed;
    private int _batch;
    private readonly MaskGCTOptions _options = new();

    public MaskGctBench(int seed)
    {
        _seed = seed;
        var layers = new List<LayerBase<float>>();
        var engine = AiDotNetEngine.Current;
        var config = new MaskGctTransformerConfiguration
        {
            Hidden = _options.DurationDim,
            Layers = _options.DurationLayers,
            Heads = _options.DurationHeads,
            Activation = _options.Activation,
        };
        _predictor = new MaskGctDurationPredictor<float>(engine, layers, config, _options.VocabSize, new Random(seed));
        double[] Weight(string name, int[] shape) => name.EndsWith(".bias", StringComparison.Ordinal)
            ? new double[shape[0]] : PilotWeights.Values(seed, name, shape);
        int hidden = config.Hidden;
        var embedding = Weight("phone.weight", [_options.VocabSize, hidden]);
        Array.Clear(embedding, embedding.Length - hidden, hidden);
        _predictor.Phone.LoadTable(embedding);
        TorchParameters.Linear(engine, _predictor.Input, 1, hidden, Weight("input.weight", [hidden, 1]), new double[hidden]);
        TorchParameters.Linear(engine, _predictor.Output, hidden, 1, Weight("output.weight", [1, hidden]), [0.0]);
        _predictor.Backbone.LoadTorchWeights(Weight, "backbone.");
        _parameters = TapeTrainingStep<float>.CollectParameters(layers, -1).ToArray();
        _optimizer = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(null, new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = _options.LearningRate,
            Beta1 = _options.Beta1,
            Beta2 = _options.Beta2,
            Epsilon = _options.Epsilon,
            WeightDecay = _options.WeightDecay,
            EnableGradientClipping = false,
        });
    }

    public long ParameterCount => _parameters.Sum(t => (long)t.Length);
    public bool ReportsGradientTime => false;
    public double? LastLoss { get; private set; }
    public (Tensor<float> Input, Tensor<float> Label) CurrentBatch { get; set; }

    public void LoadSyntheticBatch(int batchSize)
    {
        if (batchSize != 1) throw new ArgumentOutOfRangeException(nameof(batchSize), "The duration predictor accepts one sequence.");
        var values = PilotWeights.Values(_seed, "duration/" + _batch++, [Phones, 4], 1.0);
        var input = new float[Phones * 3];
        var durations = new float[Phones];
        for (int i = 0; i < Phones; i++)
        {
            durations[i] = 1 + (int)Math.Abs(values[4 * i + 1]) % 15;
            input[3 * i] = (int)Math.Abs(values[4 * i]) % (_options.VocabSize - 1);
            input[3 * i + 1] = i < Prompt ? durations[i] : 0;
            double u = (values[4 * i + 2] + 32768.5) / 65536;
            double v = (values[4 * i + 3] + 32768.5) / 65536;
            input[3 * i + 2] = (float)(Math.Sqrt(-2.0 * Math.Log(u)) * Math.Cos(2 * Math.PI * v));
        }
        CurrentBatch = (new Tensor<float>(input, [1, Phones, 3]), new Tensor<float>(durations, [1, Phones]));
    }

    private (int[] Ids, int[] PromptDurations, double[] Noise) Inputs()
    {
        var x = CurrentBatch.Input.ToArray();
        var ids = new int[Phones];
        var promptDurations = new int[Prompt];
        var noise = new double[Phones];
        for (int i = 0; i < Phones; i++)
        {
            ids[i] = (int)x[3 * i];
            if (i < Prompt) promptDurations[i] = (int)x[3 * i + 1];
            noise[i] = x[3 * i + 2];
        }
        return (ids, promptDurations, noise);
    }

    private double[] Durations()
    {
        using var scope = TensorScope.Begin();
        using var noGrad = new NoGradScope<float>();
        var (ids, promptDurations, noise) = Inputs();
        return _predictor.Generate(ids[..Prompt], promptDurations, ids[Prompt..], _options.DurationSteps,
            _options.DurationGuidance, noise[Prompt..]);
    }

    public void Forward() => _ = Durations();

    public void Backward()
    {
        var (ids, _, noise) = Inputs();
        var durations = CurrentBatch.Label.ToArray().Select(v => (int)v).ToArray();
        using var scope = TensorScope.Begin();
        using var tape = new GradientTape<float>();
        var loss = _predictor.Loss(ids, durations, Prompt, 0.5, noise);
        var gradients = tape.ComputeGradients(loss, _parameters);
        float value = loss.ToArray()[0];
        _optimizer.Step(new TapeStepContext<float>(_parameters, gradients, value));
        LastLoss = value;
    }

    public void Step() { } // AdamW ran with the gradients in Backward.
}
