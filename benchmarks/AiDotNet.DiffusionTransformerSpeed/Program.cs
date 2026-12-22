using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

// AiDotNet's side of compare.py: raw step times of one image diffusion transformer, written as JSON.
//   dotnet run -c Release -- '<the case as JSON>' <output.json>
var run = JsonSerializer.Deserialize<Case>(args[0], new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower })
    ?? throw new ArgumentException("The first argument must be the case as JSON.");

AiDotNetEngine.Current = run.Device == "cpu" ? new CpuEngine() : new DirectGpuTensorEngine();
if (AiDotNetEngine.Current is DirectGpuTensorEngine { IsGpuAvailable: false })
    throw new InvalidOperationException("--device cuda was asked for, and no GPU is available.");
var engine = AiDotNetEngine.Current;

bool flux = run.SingleLayers > 0;
using MMDiTNoisePredictor<float> model = flux ? new FluxDoubleStreamPredictor<float>(new FluxTransformerOptions
{
    NumJointLayers = run.Layers,
    NumSingleLayers = run.SingleLayers,
    NumHeads = run.Heads,
    UseQueryKeyNormalization = run.QkNorm,
}, seed: 1) : new MMDiTNoisePredictor<float>(new MMDiTOptions
{
    NumLayers = run.Layers,
    NumHeads = run.Heads,
    PositionTableSize = run.PositionTable,
    UseQueryKeyNormalization = run.QkNorm,
    DualAttentionLayers = Enumerable.Range(0, run.DualLayers).ToArray(),
}, seed: 1);
var latent = Wave(run.Batch, 16, run.Side, run.Side);
var target = Wave(run.Batch, 16, run.Side, run.Side);
var text = Wave(run.Batch, run.TextTokens, 4096);
var pooled = Wave(run.Batch, flux ? 768 : 2048);

var predict = Measure(() =>
{
    using var _ = new NoGradScope<float>();
    // Reading a value makes the device finish.
    return model.PredictNoise(latent, 500, text, pooled)[0];
});

var optimizer = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(model,
    new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
    {
        InitialLearningRate = 1e-4, WeightDecay = 0.01, EnableGradientClipping = true, MaxGradientNorm = 1.0,
    });
var parameters = model.GetParameterChunks().ToArray();
var train = Measure(() =>
{
    using var tape = new GradientTape<float>();
    var difference = engine.TensorSubtract(model.PredictNoise(latent, 500, text, pooled), target);
    var loss = engine.ReduceMean(engine.TensorMultiply(difference, difference), new[] { 0, 1, 2, 3 }, false);
    var gradients = tape.ComputeGradients(loss, sources: parameters);
    optimizer.Step(new TapeStepContext<float>(parameters, gradients, loss[0]));
    return parameters[0][0];
});

File.WriteAllText(args[1], JsonSerializer.Serialize(new
{
    parameters = model.ParameterCount,
    predict_ms = predict,
    train_ms = train,
    peak_working_set_bytes = Process.GetCurrentProcess().PeakWorkingSet64,
}));

double[] Measure(Func<float> step)
{
    for (int i = 0; i < run.Warmup; i++) step();
    var times = new double[run.Steps];
    for (int i = 0; i < times.Length; i++)
    {
        long start = Stopwatch.GetTimestamp();
        float value = step();
        times[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        if (float.IsNaN(value))
            throw new InvalidOperationException(string.Create(CultureInfo.InvariantCulture, $"Step {i} gave NaN."));
    }
    return times;
}

static Tensor<float> Wave(params int[] shape) => new(
    Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b)).Select(i => (float)Math.Sin(0.37 * i)).ToArray(), shape);

internal sealed record Case(
    string Device, int Layers, int Heads, int PositionTable, bool QkNorm, int DualLayers, int SingleLayers,
    int Batch, int Side, int TextTokens, int Warmup, int Steps);
