using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.Tensors.Engines;
using AiDotNet.Training;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// One 256-pixel RGB image and one structure, through MedicalSAM2's training objective and public Predict.
/// The Small encoder, decoder and memory encoder have their released dimensions. One frame
/// starts with an empty bank. This row does not measure propagation through a volume.
/// </summary>
internal sealed class MedicalSam2Bench : IBenchmarkModel
{
    internal const int Side = 256;
    private readonly MedicalSAM2<float> _model;
    private readonly GradientDescentOptimizer<float, Tensor<float>, Tensor<float>> _optimizer;
    private readonly Sam2VideoTraining<float> _trainer;
    private readonly Random _random;
    private Tensor<float>? _lastMask;

    // Fixed annotated interactions avoid changing the workload because a single borderline
    // logit crossed zero and altered the next random error pixel. First click + seven refinements.
    private static readonly (double X, double Y, int Label)[] Clicks =
    [
        (120, 136, 1), (32, 32, 0), (88, 104, 1), (205, 142, 0),
        (156, 164, 1), (48, 228, 0), (125, 204, 1), (117, 46, 0),
    ];

    public MedicalSam2Bench(int seed)
    {
        var architecture = new NeuralNetworkArchitecture<float>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.BinaryClassification, inputHeight: Side, inputWidth: Side, inputDepth: 3, outputSize: 1);
        _optimizer = PilotWeights.Sgd(1e-4);
        var options = new MedicalSAM2Options
        {
            ModelSize = MedicalSAM2ModelSize.Small, ImageSize = Side, DropPath = 0, Seed = seed,
        };
        _model = new MedicalSAM2<float>(architecture, _optimizer, options: options);
        _random = new Random(seed + 1);
        _trainer = new Sam2VideoTraining<float>(AiDotNetEngine.Current, _model.Network, new Sam2TrainingSettings
        {
            Bank = new Sam2BankSettings(options.MemoryBankCapacity, options.ConfidenceThreshold,
                options.MemoryBankRule, options.MemoryResampling),
            CorrectionPoints = Clicks.Length - 1,
        });
        _model.LoadTorchWeights((name, shape) => Weights(seed, name, shape));
        ParameterCount = _model.TrainableParameterCount;
    }

    // Counter-based initialization shared with medical_sam2.py, indexed by the HF tensor
    // name and offset, independent of serialization order or device RNG state.
    internal static double[] Weights(int seed, string name, int[] shape)
    {
        bool fourier = name.EndsWith("positional_embedding", StringComparison.Ordinal);
        if (fourier || (name.EndsWith(".weight", StringComparison.Ordinal) && !name.Contains("layer_norm", StringComparison.Ordinal)))
            return PilotWeights.Values(seed, name, shape, fourier ? 1.0 / 16384 : 1.0 / 1048576);
        var values = new double[shape.Aggregate(1, (n, d) => checked(n * d))];
        if (name == "mask_decoder.pred_obj_score_head.proj_out.bias")
            Array.Fill(values, 2.0);
        else if (name.Contains("layer_norm", StringComparison.Ordinal) && name.EndsWith(".weight", StringComparison.Ordinal))
            Array.Fill(values, 1.0);
        else if (name.EndsWith(".scale", StringComparison.Ordinal))
            Array.Fill(values, 1e-6);
        return values;
    }

    public long ParameterCount { get; }
    public bool ReportsGradientTime => false;
    public double? LastLoss { get; private set; }
    public (Tensor<float> Input, Tensor<float> Label) CurrentBatch { get; set; }

    public void LoadSyntheticBatch(int batchSize)
    {
        if (batchSize != 1) throw new ArgumentOutOfRangeException(nameof(batchSize), "One image per set is required.");
        var input = new Tensor<float>(new[] { 1, 3, Side, Side });
        var mask = new Tensor<float>(new[] { 1, Side, Side });
        var pixels = input.AsWritableSpan();
        var labels = mask.AsWritableSpan();
        for (int i = 0; i < labels.Length; i++)
        {
            int y = i / Side, x = i % Side;
            bool inside = (x - 120) * (x - 120) + (y - 136) * (y - 136) < 72 * 72;
            labels[i] = inside ? 1 : 0;
            for (int c = 0; c < 3; c++)
                pixels[c * labels.Length + i] = (((13 * x + 7 * y + 29 * c) & 127) + (inside ? 128 : 0)) / 256f;
        }
        CurrentBatch = (input, mask);
    }

    public void Forward() => _lastMask = _model.Predict(CurrentBatch.Input);
    public void Backward()
    {
        _model.SetTrainingMode(true);
        try
        {
            // Sam2Runtime.Train uses the same trainer and eager objective step, but draws
            // a random click from its own thresholded logits instead of replaying annotations.
            using var scope = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
            var frame = _model.Network.Normalize(CurrentBatch.Input);
            double[] mask = Array.ConvertAll(CurrentBatch.Label.ToArray(), x => (double)x);
            var initial = new Sam2Prompt<float>(
                new Tensor<float>(new[] { (float)Clicks[0].X, (float)Clicks[0].Y }, new[] { 1, 1, 2 }),
                new Tensor<float>(new[] { (float)Clicks[0].Label }, new[] { 1, 1 }), null);
            var plan = new Sam2VideoTraining<float>.Plan([0], [0], new() { [0] = initial }, [0], false);
            var parameters = TapeTrainingStep<float>.CollectParameters(_model.Layers);
            LastLoss = TapeTrainingStepper<float>.EagerObjectiveStep(parameters,
                () => _trainer.Loss([frame], [mask], plan, _random, (_, i) => Clicks[i + 1]), _optimizer);
        }
        finally
        {
            _model.SetTrainingMode(false);
        }
    }

    public void Step() { } // EagerObjectiveStep already performed SGD.
    internal Tensor<float> LastMask => _lastMask ?? throw new InvalidOperationException("No prediction yet.");
}
