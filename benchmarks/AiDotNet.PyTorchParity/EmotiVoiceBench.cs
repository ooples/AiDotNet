using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.StyleEmotion;
using AiDotNet.Training;

/// <summary>
/// EmotiVoice's SimBERT style encoder and classification heads. This stage works on IDs and labels.
/// Using the production encoder directly avoids initializing the unrelated acoustic and vocoder stages.
/// For paired replay we disable stochastic encoder dropout and fix one inverted classifier mask in both twins.
/// All encoder, pooler and classifier weights are trained.
/// </summary>
internal sealed class EmotiVoiceBench : IBenchmarkModel
{
    private const int Tokens = 64;
    private readonly int _seed;
    private int _batch;
    private readonly BertNetwork<float> _encoder;
    private readonly DenseLayer<float> _pooler;
    private readonly DenseLayer<float>[] _heads;
    private readonly Tensor<float> _classifierMask;
    private readonly int[] _classes;
    private readonly Tensor<float>[] _parameters;
    private readonly AdamOptimizer<float, Tensor<float>, Tensor<float>> _optimizer;

    public EmotiVoiceBench(int seed)
    {
        _seed = seed;
        var options = new EmotiVoiceOptions();
        var config = options.StyleBert;
        var engine = AiDotNetEngine.Current;
        int hidden = config.Hidden;
        var layers = new List<LayerBase<float>>();
        _encoder = new BertNetwork<float>(engine, layers, config) { Training = false };
        _encoder.LoadTorchWeights((name, shape) =>
        {
            if (name.EndsWith(".bias", StringComparison.Ordinal)) return new double[shape[0]];
            if (name.EndsWith("LayerNorm.weight", StringComparison.Ordinal))
                return Enumerable.Repeat(1.0, shape[0]).ToArray();
            return PilotWeights.Values(seed, name, shape);
        });

        DenseLayer<float> Add(string name, int outputs)
        {
            var layer = StyleTtsOps.Linear<float>(outputs);
            layers.Add(layer);
            TorchParameters.Linear(engine, layer, hidden, outputs, PilotWeights.Values(seed, name + ".weight", [outputs, hidden]), new double[outputs]);
            return layer;
        }
        _pooler = Add("pooler", hidden);
        _classes = [options.PitchLabels, options.SpeedLabels, options.EnergyLabels, options.EmotionLabels];
        _heads = _classes.Select((size, i) => Add($"heads.{i}", size)).ToArray();
        var mask = PilotWeights.Values(seed, "pooled-mask", [1, hidden], 1.0 / 65536)
            .Select(v => v < -0.4 ? 0f : (float)(1.0 / 0.9)).ToArray();
        _classifierMask = new Tensor<float>(mask, [1, hidden]);
        _parameters = TapeTrainingStep<float>.CollectParameters(layers, -1).ToArray();
        _optimizer = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null, new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = options.LearningRate,
            Beta1 = options.Beta1,
            Beta2 = options.Beta2,
            Epsilon = options.Epsilon,
            EnableGradientClipping = false,
        });
    }

    public long ParameterCount => _parameters.Sum(t => (long)t.Length);
    public bool ReportsGradientTime => false;
    public double? LastLoss { get; private set; }
    public (Tensor<float> Input, Tensor<float> Label) CurrentBatch { get; set; }

    public void LoadSyntheticBatch(int batchSize)
    {
        if (batchSize != 1) throw new ArgumentOutOfRangeException(nameof(batchSize), "StyleEmbedding accepts one sequence.");
        var raw = PilotWeights.Values(_seed, "style/" + _batch++, [Tokens + 4], 1.0);
        var ids = new float[Tokens];
        for (int i = 1; i < Tokens - 1; i++) ids[i] = 103 + (int)Math.Abs(raw[i]) % (_encoder.Configuration.VocabSize - 103);
        ids[0] = 101;
        ids[^1] = 102;
        var labels = _classes.Select((n, i) => (float)((int)Math.Abs(raw[Tokens + i]) % n)).ToArray();
        CurrentBatch = (new Tensor<float>(ids, [1, Tokens]), new Tensor<float>(labels, [1, 4]));
    }

    // Same first-position pooler and four summed log-softmax losses as EmotiVoice.Pooled / TrainStyleEncoder.
    private Tensor<float> Pooled()
    {
        var ids = CurrentBatch.Input.ToArray();
        var grid = new int[1, Tokens];
        for (int i = 0; i < Tokens; i++) grid[0, i] = (int)ids[i];
        var states = _encoder.Encode(grid);
        int hidden = _encoder.Configuration.Hidden;
        var engine = AiDotNetEngine.Current;
        var first = engine.Reshape(engine.TensorSlice(states, [0, 0, 0], [1, 1, hidden]), [1, hidden]);
        return engine.Tanh(_pooler.Forward(first));
    }

    public void Forward()
    {
        using var scope = TensorScope.Begin();
        using var noGrad = new NoGradScope<float>();
        _ = Pooled();
    }

    public void Backward()
    {
        var labels = CurrentBatch.Label.ToArray();
        var engine = AiDotNetEngine.Current;
        using var scope = TensorScope.Begin();
        using var tape = new GradientTape<float>();
        var pooled = engine.TensorMultiply(Pooled(), _classifierMask);
        Tensor<float> Loss(int i)
        {
            var logp = engine.TensorLogSoftmax(_heads[i].Forward(pooled), axis: -1);
            return engine.TensorNegate(engine.TensorSlice(engine.Reshape(logp, [_classes[i]]), [(int)labels[i]], [1]));
        }
        var loss = engine.TensorAdd(engine.TensorAdd(Loss(0), Loss(1)), engine.TensorAdd(Loss(2), Loss(3)));
        var gradients = tape.ComputeGradients(loss, _parameters);
        float value = loss.ToArray()[0];
        _optimizer.Step(new TapeStepContext<float>(_parameters, gradients, value));
        LastLoss = value;
    }

    public void Step() { } // Adam ran with the gradients in Backward.
}
