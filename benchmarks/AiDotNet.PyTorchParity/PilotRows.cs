using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TransferLearning.DomainAdaptation;

/// <summary>
/// Base of the rows whose model does not train on a pair of tensors. The harness passes batches around as tensors, so each
/// batch gets a one-element tensor as its handle.
/// </summary>
internal abstract class BatchRow<TBatch>(int seed) : IBenchmarkModel where TBatch : class
{
    private readonly Dictionary<Tensor<float>, TBatch> _batches = new(ReferenceEqualityComparer.Instance);
    private Tensor<float> _handle = Tensor<float>.Empty();

    protected Random Random { get; } = new(seed);
    protected TBatch Batch => _batches[_handle];

    public abstract long ParameterCount { get; }
    public virtual double? FirstLoss => null;
    public abstract double? LastLoss { get; }

    public (Tensor<float> Input, Tensor<float> Label) CurrentBatch
    {
        get => (_handle, _handle);
        set => _handle = value.Input;
    }

    public void LoadSyntheticBatch(int batchSize)
    {
        _handle = new Tensor<float>([1]);
        _batches[_handle] = Create(batchSize);
    }

    protected abstract TBatch Create(int batchSize);
    public abstract void Forward();

    /// <summary>The whole training step; the models update their weights in it.</summary>
    public abstract void Backward();

    public void Step()
    {
    }

    protected float Gaussian() => (float)(Math.Sqrt(-2 * Math.Log(1 - Random.NextDouble())) * Math.Cos(2 * Math.PI * Random.NextDouble()));

    protected Tensor<float> Ids(int count, int low, int high)
    {
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = Random.Next(low, high);
        return new Tensor<float>(values, [count]);
    }
}

/// <summary>
/// The "deep-coral" row: <see cref="DeepCoralClassifier{T}"/> with its default settings, 4096 features and hidden units and 31
/// classes. The classifier trains with a whole fit from new weights, so one training step is one fit of 2,000 updates. The
/// first loss is the objective one update after the start, the last loss the objective after the last fit. Inference is the
/// class probabilities of a batch. The twin is pilot_rows.py's <c>DeepCoral</c>.
/// </summary>
internal sealed class AiDotNetDeepCoralRow : BatchRow<AiDotNetDeepCoralRow.Data>
{
    private const int Features = 4096, Hidden = 4096, Classes = 31, SourceBatches = 22, TargetRows = 795;

    internal sealed record Data(int Batch, Matrix<float> First, Matrix<float> Source, Vector<float> Labels, Matrix<float> Target);

    private readonly int _seed;
    private readonly DeepCoralClassifier<float> _model;

    public AiDotNetDeepCoralRow(int seed) : base(seed)
    {
        _seed = seed;
        // A classifier has its weights only after a fit.
        LoadSyntheticBatch(2);
        _model = Fitted(1);
        ParameterCount = _model.ParameterCount;
    }

    public override long ParameterCount { get; }

    private DeepCoralClassifier<float> Fitted(int? updates)
    {
        var options = new DeepCoralClassifierOptions<float> { HiddenUnits = Hidden, BatchSize = Batch.Batch, Seed = _seed };
        if (updates is { } count) options.MaxIterations = count;
        var model = new DeepCoralClassifier<float>(options);
        model.TrainWithTargetDomain(Batch.Source, Batch.Labels, Batch.Target);
        return model;
    }

    /// <summary>Features are ReLU outputs around a center per class; the target domain has the same classes, shifted and noisier.</summary>
    protected override Data Create(int batchSize)
    {
        var centers = new float[Classes * Features];
        for (int i = 0; i < centers.Length; i++) centers[i] = Gaussian();
        Matrix<float> Domain(int rows, float shift, float noise)
        {
            var values = new float[rows * Features];
            for (int row = 0; row < rows; row++)
                for (int f = 0; f < Features; f++)
                    values[row * Features + f] = Math.Max(0, centers[row % Classes * Features + f] + shift + noise * Gaussian());
            return new Tensor<float>(values, [rows, Features]).ToMatrix();
        }

        int count = Math.Max(SourceBatches * batchSize, Classes);
        var source = Domain(count, 0f, 1f);
        return new Data(batchSize, source.GetRows(Enumerable.Range(0, batchSize).ToArray()), source,
            new Vector<float>(Enumerable.Range(0, count).Select(row => (float)(row % Classes)).ToArray()), Domain(TargetRows, 0.3f, 1.2f));
    }

    public override void Forward() => _ = _model.PredictProbabilities(Batch.First);

    private DeepCoralClassifier<float>? _trained;
    private Data? _data;

    public override void Backward()
    {
        _trained = Fitted(null);
        _data = Batch;
    }

    public override double? FirstLoss => Objective(Fitted(1), Batch);
    public override double? LastLoss => _trained is { } model && _data is { } data ? Objective(model, data) : null;

    private static double Objective(DeepCoralClassifier<float> model, Data data)
    {
        var probabilities = model.PredictProbabilities(data.Source);
        double loss = Enumerable.Range(0, data.Labels.Length).Average(row => -Math.Log(probabilities[row, (int)data.Labels[row]]));
        return loss + model.ComputeCoralLoss(data.Source, data.Target);
    }
}

/// <summary>What the speech rows share: ten seconds of speech, and one utterance per step.</summary>
internal abstract class SpeechRow(int seed) : BatchRow<TtsTrainingSample<float>>(seed)
{
    protected const int Frames = 500, Phones = 120, Seconds = 10;

    private double? _loss;

    protected static NeuralNetworkArchitecture<float> Architecture(int seed) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1) { RandomSeed = seed };

    /// <summary>The weights the row trains; benchmark.py counts its network's parameters.</summary>
    protected static long Count(IEnumerable<LayerBase<float>> layers) =>
        AiDotNet.Training.TapeTrainingStep<float>.CollectParameters(layers.Cast<ILayer<float>>().ToList()).Sum(weights => (long)weights.Length);

    protected Tensor<float> Recording(int sampleRate)
    {
        var values = new float[Seconds * sampleRate];
        for (int i = 0; i < values.Length; i++)
            values[i] = 0.2f * (float)Math.Sin(2 * Math.PI * (120 + 80 * Math.Sin(i * 3.0 / sampleRate)) * i / sampleRate) + 0.02f * Gaussian();
        return new Tensor<float>(values, [values.Length]);
    }

    protected abstract TtsTrainingSample<float> Sample();

    /// <summary>The model's training step; returns its loss.</summary>
    protected abstract double Train(TtsTrainingSample<float> sample);

    protected override TtsTrainingSample<float> Create(int batchSize) => batchSize == 1 ? Sample()
        : throw new ArgumentOutOfRangeException(nameof(batchSize), "The model trains on one utterance per step; run the row at batch size 1.");

    public override void Backward() => _loss = Train(Batch);

    public override double? LastLoss => _loss;
}

/// <summary>
/// The "pheme-t2s" and "pheme-s2a" rows: a training step of one of the two networks of <see cref="Pheme{T}"/> with the paper's
/// optimizer, without its 10,000 warm-up updates: with them the few updates measured here would hardly move the weights.
/// Inference is the same objective in evaluation mode. The twins are pilot_rows.py's <c>PhemeText</c> and <c>PhemeAcoustic</c>.
/// </summary>
internal sealed class AiDotNetPhemeRow : SpeechRow
{
    private const int Codes = 1024, Codebooks = 8, Symbols = 95;

    private readonly Pheme<float> _model;

    public AiDotNetPhemeRow(int seed, PhemeTrainingStage stage) : base(seed)
    {
        _model = new Pheme<float>(Architecture(seed), new PhemeOptions { TextWarmupSteps = 0, AcousticWarmupSteps = 0, SamplingSeed = seed })
        {
            CurrentStage = stage,
        };
        ParameterCount = Count(stage == PhemeTrainingStage.TextToSemantic ? _model.TextToSemanticLayers : _model.SemanticToAcousticLayers);
    }

    public override long ParameterCount { get; }

    protected override TtsTrainingSample<float> Sample() => new()
    {
        Tokens = Ids(Phones, 5, Symbols),
        CodecTokens = SpeechCodes(),
        SpeakerReference = Recording(16000),
    };

    /// <summary>pilot_rows.py's <c>speech_codes</c>: 32 codes per codebook, because uniformly random ones have nothing to learn.</summary>
    private Tensor<float> SpeechCodes()
    {
        var values = new float[Frames * Codebooks];
        for (int i = 0; i < values.Length; i++) values[i] = (Random.Next(32) * 31 + i % Codebooks) % Codes;
        return new Tensor<float>(values, [Frames, Codebooks]);
    }

    protected override double Train(TtsTrainingSample<float> sample)
    {
        _model.Train(sample);
        return _model.GetLastLoss();
    }

    public override void Forward() => _ = _model.EvaluateTrainingObjective(Batch);
}

/// <summary>
/// The "vevo-ar" and "vevo-flow" rows: a training step of Vevo-TTS's autoregressive transformer or of the flow-matching
/// transformer of <see cref="Vevo{T}"/>, with the release's optimizer and without its 32,000 warm-up updates. The model computes
/// a recording's mel and tokens on first use and keeps them, so measured steps start from them, as the twins do. Inference is
/// the same objective in evaluation mode. The twins are pilot_rows.py's <c>VevoStyle</c> and <c>VevoFlow</c>.
/// </summary>
internal sealed class AiDotNetVevoRow : SpeechRow
{
    private readonly Vevo<float> _model;
    private readonly int _phones;

    public AiDotNetVevoRow(int seed, VevoStage stage) : base(seed)
    {
        // The voice-conversion transformer is a third network that neither row runs.
        var options = new VevoOptions { CurrentStage = stage, WarmupSteps = 0, VoiceConversion = false, TrainingSeed = seed };
        _phones = options.PhoneVocabulary;
        _model = new Vevo<float>(Architecture(seed), options);
        ParameterCount = Count(_model.StageLayers());
    }

    public override long ParameterCount { get; }

    protected override TtsTrainingSample<float> Sample() => new() { Tokens = Ids(Phones, 0, _phones), Audio = Recording(24000) };

    protected override double Train(TtsTrainingSample<float> sample)
    {
        _model.Train(sample);
        return _model.GetLastLoss();
    }

    public override void Forward() => _ = _model.EvaluateTrainingObjective(Batch);
}

/// <summary>
/// The "medical-sam2" and "medical-sam2-volume" rows: a training step of <see cref="MedicalSAM2{T}"/> with its default settings on
/// one set of images, or on the slices of one volume, without the warm-up updates. The prompts of a step come from the same
/// generator as the twin's, so both sides make the same number of clicks. The first and last loss are those of the first of the
/// four batches. Inference segments the set from a click on its first image, or the volume from the mask of its first slice.
/// The twin is medical_sam2_twin.py's <c>MedicalSam2</c>.
/// </summary>
internal sealed class AiDotNetMedicalSam2Row : BatchRow<AiDotNetMedicalSam2Row.Data>
{
    private const int Size = 256, Plans = 4, PlanStep = 7919;

    internal sealed record Data(Tensor<float> Images, Tensor<float> Masks, long Plan, List<Tensor<float>> Set, float[,] Click,
        Tensor<float> Volume, Dictionary<int, Tensor<float>> FirstMask);

    /// <summary>Draws a step's prompts as medical_sam2_twin.py's <c>Draws</c> does, and everything after them from another
    /// generator, which dropout uses.</summary>
    private sealed class PlanRandom(long state, Random rest) : Random
    {
        // A plan takes at most 16 draws; what is left of them goes to the first clicks.
        private int _left = 16;

        public override double NextDouble()
        {
            if (_left == 0) return rest.NextDouble();
            _left--;
            state = (state * 1103515245 + 12345) % 2147483648;
            return state / 2147483648.0;
        }

        public override int Next(int maxValue) => _left == 0 ? rest.Next(maxValue) : (int)(NextDouble() * maxValue);
        public override int Next(int minValue, int maxValue) => minValue + Next(maxValue - minValue);
        public override int Next() => rest.Next();
        public override void NextBytes(byte[] buffer) => rest.NextBytes(buffer);
    }

    private readonly bool _volume;
    private readonly MedicalSAM2<float> _model;
    private int _made;
    private double? _loss;

    public AiDotNetMedicalSam2Row(int seed, bool volume) : base(seed)
    {
        _volume = volume;
        var architecture = new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional, NeuralNetworkTaskType.BinaryClassification,
            inputHeight: Size, inputWidth: Size, inputDepth: 3, outputSize: 1);
        _model = new MedicalSAM2<float>(architecture, options: new MedicalSAM2Options { WarmupSteps = 0, Seed = seed });
        ParameterCount = AiDotNet.Training.TapeTrainingStep<float>.CollectParameters(_model.LayersIncludingComponents())
            .Sum(weights => (long)weights.Length);
    }

    public override long ParameterCount { get; }

    /// <summary>Noisy images with a brighter ellipse that moves and grows from one to the next.</summary>
    protected override Data Create(int batchSize)
    {
        const int Pixels = Size * Size;
        var masks = new float[batchSize * Pixels];
        var images = new float[batchSize * 3 * Pixels];
        for (int t = 0; t < batchSize; t++)
            for (int i = 0; i < Pixels; i++)
            {
                double x = (i % Size - (0.4 + 0.02 * t) * Size) / ((0.15 + 0.01 * t) * Size), y = (i / Size - (0.55 - 0.02 * t) * Size) / (0.2 * Size);
                float mask = x * x + y * y <= 1 ? 1 : 0;
                masks[t * Pixels + i] = mask;
                for (int c = 0; c < 3; c++) images[(t * 3 + c) * Pixels + i] = Math.Clamp(0.3f + 0.4f * mask + 0.1f * Gaussian(), 0f, 1f);
            }

        var set = Enumerable.Range(0, batchSize)
            .Select(t => new Tensor<float>(images.AsSpan(t * 3 * Pixels, 3 * Pixels).ToArray(), [3, Size, Size])).ToList();
        var inside = Enumerable.Range(0, Pixels).Where(i => masks[i] > 0).ToList();
        float[,] click = { { (float)Math.Round(inside.Average(i => i % Size)), (float)Math.Round(inside.Average(i => i / Size)) } };
        // A volume is [C, D, H, W].
        var volume = new float[images.Length];
        for (int t = 0; t < batchSize; t++)
            for (int c = 0; c < 3; c++)
                Array.Copy(images, (t * 3 + c) * Pixels, volume, (c * batchSize + t) * Pixels, Pixels);
        return new Data(new Tensor<float>(images, [batchSize, 3, Size, Size]), new Tensor<float>(masks, [batchSize, Size, Size]),
            (_made++ % Plans + 1) * PlanStep, set, click, new Tensor<float>(volume, [3, batchSize, Size, Size]),
            new Dictionary<int, Tensor<float>> { [0] = new(masks.AsSpan(0, Pixels).ToArray(), [Size, Size]) });
    }

    public override void Backward()
    {
        var batch = Batch;
        _model.Runtime.TrainingRandom = new PlanRandom(batch.Plan, Random);
        if (_volume) _model.TrainOnVolume(batch.Volume, batch.Masks);
        else _model.Train(batch.Images, batch.Masks);
        if (batch.Plan == PlanStep) _loss = _model.GetLastLoss();
    }

    public override double? LastLoss => _loss;

    public override void Forward()
    {
        if (_volume) _ = _model.SegmentVolume(Batch.Volume, Batch.FirstMask);
        else _ = _model.SegmentImageSet(Batch.Set, 0, Batch.Click, [1]);
    }
}
