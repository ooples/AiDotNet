// AiDotNet ⇄ PyTorch parity benchmark harness.
//
// A self-contained, in-repo twin of the AIsEval aidotnet-benchmarks project
// (https://github.com/ooples/AIsEval). It builds the SAME four reference
// models — MLP / CNN / LSTM / Transformer — with paper-matched layer shapes,
// runs the SAME training + multi-batch inference measurement loop, and emits
// the SAME JSON schema as the PyTorch side (pytorch/benchmark.py), so the two
// reports drop straight into the same comparison.
//
// Why this lives in the AiDotNet repo (vs only in AIsEval): it references the
// working-tree AiDotNet *source* (ProjectReference, not a NuGet package), so it
// measures the CURRENT branch. That makes it the validation harness for changes
// like PR #1469 (default-Adam fused-training gate) and the
// FeedForwardNeuralNetwork.Predict -> IEngine.MlpForward fused-inference wiring,
// which a released-package benchmark cannot see until a publish.
//
// Usage:
//   dotnet run -c Release --project benchmarks/AiDotNet.PyTorchParity -- \
//       --models mlp,cnn,lstm,transformer,mlp-fused --output results/aidotnet.json
// Then run the PyTorch side (see pytorch/README in this folder) and compare.

using AiDotNet.ActivationFunctions;
using AiDotNet.Configuration;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.PyTorchParity;
using AiDotNet.Tensors.LinearAlgebra;
using System.Diagnostics;
using System.Text.Json;

// Fair comparison vs PyTorch-CPU: force the native CPU engine.
//
// AiDotNet.Tensors ships a [ModuleInitializer] (GpuAutoDetectModuleInit) that
// auto-detects a GPU/OpenCL device at assembly load and switches the global
// engine to DirectGpu/OpenCL. On an integrated-GPU rig that path is SLOWER than
// the native OneDNN/OpenBLAS CPU path for these small-to-medium workloads, and
// is not the path the Tensors micro-benchmarks beat PyTorch-CPU on. ResetToCpu()
// pins the CPU engine so this harness compares CPU-vs-CPU. (AIDOTNET_DISABLE_GPU=1
// is the documented before-startup opt-out; this in-code reset also covers the
// published-DLL path where launchSettings env vars don't apply.)
// `--device cuda` instead adopts the DirectGpu engine and refuses to run if it is not
// adopted: a CUDA row measured on the CPU engine would be compared against PyTorch-CUDA.
if (BenchmarkDeviceArg.Parse(args) == BenchmarkDevice.Cuda)
{
    AiDotNet.Tensors.Engines.AiDotNetEngine.AutoDetectAndConfigureGpu(verbose: true);
    if (AiDotNet.Tensors.Engines.AiDotNetEngine.Current is not AiDotNet.Tensors.Engines.DirectGpuTensorEngine)
        throw new InvalidOperationException(
            $"--device cuda requested but the engine is {AiDotNet.Tensors.Engines.AiDotNetEngine.Current.GetType().Name}; " +
            "is AIDOTNET_DISABLE_GPU set in the environment?");
}
else
{
    AiDotNet.Tensors.Engines.AiDotNetEngine.ResetToCpu();
}
Console.WriteLine($"[bench] engine: {AiDotNet.Tensors.Engines.AiDotNetEngine.Current.GetType().Name} ({BenchStats.DeviceName})");

// Opt-in (AIDOTNET_FUSED_DIAG=1): surface whether the compiled fused-optimizer
// training path actually runs (Hit) or silently falls back to the eager tape
// (and why). This is the exact instrument that found the "compiled training does
// nothing" bug fixed by PR #1469: EnableCompilation defaults to true and the
// fused step is ATTEMPTED every step, but if TryMapToFusedOptimizerConfig rejects
// the model's optimizer, every step silently falls back to the eager tape. The
// fallback is invisible at the default Silent diagnostic level — only PerStep
// surfaces the FusedOptimizerPathEvent. With the fix, Hit=True should appear.
var fusedDiag = Environment.GetEnvironmentVariable("AIDOTNET_FUSED_DIAG") == "1";
// AiDotNet.Tensors has had no native BLAS since its #368, and nothing reads AIDOTNET_BLAS_THREADS: a run "pinned" with it
// used the physical core count. AIDOTNET_CPU_THREADS is the setting the CPU kernels honour.
if (!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("AIDOTNET_BLAS_THREADS"))
    && string.IsNullOrEmpty(Environment.GetEnvironmentVariable("AIDOTNET_CPU_THREADS")))
{
    Console.Error.WriteLine(
        "[bench] WARNING: AIDOTNET_BLAS_THREADS has no effect; set AIDOTNET_CPU_THREADS to pin AiDotNet's CPU threads " +
        $"(running at {AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism}).");
}
if (fusedDiag)
{
    // Engine warnings (a failed CUDA graph capture, a GPU kernel fallback) go to Trace; show them here.
    System.Diagnostics.Trace.Listeners.Add(new System.Diagnostics.TextWriterTraceListener(Console.Out));
    AiDotNet.Configuration.TrainingDiagnosticsConfig.Level =
        AiDotNet.Configuration.TrainingDiagnosticLevel.PerStep;
    AiDotNet.Training.CompiledTapeTrainingStep<float>.ResetFusedStepCount();
    var fusedSeen = new HashSet<string>();
    AiDotNet.Configuration.TrainingDiagnosticsConfig.Sink = evt =>
    {
        if (evt is AiDotNet.Configuration.FusedOptimizerPathEvent f)
        {
            var key = $"{f.Hit}:{f.Reason}";
            if (fusedSeen.Add(key))
                Console.WriteLine($"[bench] FUSED-PATH event: Hit={f.Hit} Reason={f.Reason ?? "(none)"}");
        }
    };
}

// `--classical DIR [--repeats N] [--seed N] [--rows a,b]`: the classical-ML rows (ClassicalBench.cs), on the CPU engine; then run
// pytorch/classical.py DIR for the scikit-learn, XGBoost and LightGBM side.
int classicalAt = Array.IndexOf(args, "--classical");
if (classicalAt >= 0 && classicalAt + 1 < args.Length)
{
    int Flag(string name, int fallback)
        => Array.IndexOf(args, name) is int at and >= 0 && at + 1 < args.Length
            && int.TryParse(args[at + 1], out int value) ? value : fallback;
    int rowsAt = Array.IndexOf(args, "--rows");
    var only = rowsAt >= 0 && rowsAt + 1 < args.Length
        ? args[rowsAt + 1].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
        : Array.Empty<string>();
    return AiDotNet.PyTorchParity.ClassicalBench.Run(args[classicalAt + 1], Flag("--repeats", 9), Flag("--seed", 42), only);
}

// `--timeseries DIR [--device cpu|cuda] [--epochs N] [--series-length N] [--seed N] [--rows a,b]`: the forecaster rows
// (TimeSeriesBench.cs) on the engine --device chose above; then run pytorch/timeseries.py DIR --device ... --compile.
int timeSeriesAt = Array.IndexOf(args, "--timeseries");
if (timeSeriesAt >= 0 && timeSeriesAt + 1 < args.Length)
{
    int Flag(string name, int fallback)
        => Array.IndexOf(args, name) is int at and >= 0 && at + 1 < args.Length
            && int.TryParse(args[at + 1], out int value) ? value : fallback;
    int rowsAt = Array.IndexOf(args, "--rows");
    var only = rowsAt >= 0 && rowsAt + 1 < args.Length
        ? args[rowsAt + 1].Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
        : Array.Empty<string>();
    return AiDotNet.PyTorchParity.TimeSeriesBench.Run(args[timeSeriesAt + 1], Flag("--epochs", 6),
        Flag("--series-length", 20_000), Flag("--seed", 42), only);
}

int hifiFingerprintAt = Array.IndexOf(args, "--hash-hifigan-initial-state");
if (hifiFingerprintAt >= 0)
{
    if (hifiFingerprintAt + 1 >= args.Length) throw new ArgumentException("--hash-hifigan-initial-state requires a fresh output path.");
    int seedAt = Array.IndexOf(args, "--seed");
    int seed = seedAt >= 0 ? int.Parse(args[seedAt + 1], System.Globalization.CultureInfo.InvariantCulture) : 1234;
    return HifiGanInitialStateFingerprint.Run(args[hifiFingerprintAt + 1], seed);
}

int hifiReferenceAt = Array.IndexOf(args, "--verify-hifigan");
if (hifiReferenceAt >= 0)
{
    if (hifiReferenceAt + 1 >= args.Length) throw new ArgumentException("--verify-hifigan requires a reference directory.");
    string directory = args[hifiReferenceAt + 1];
    int outputAt = Array.IndexOf(args, "--output");
    string output = outputAt >= 0 && outputAt + 1 < args.Length ? args[outputAt + 1]
        : Path.Combine(directory, "aidotnet-equivalence.json");
    int fixtureAt = Array.IndexOf(args, "--hifigan-fixture");
    if (fixtureAt >= 0 && fixtureAt + 1 >= args.Length) throw new ArgumentException("Missing explicit shared fixture path.");
    return HifiGanReferenceVerifier.Run(directory, output, fixtureAt >= 0 ? args[fixtureAt + 1] : null);
}


if (args is ["--ddp-iris-cpu", var irisFixture, var irisOutput])
{
    await IrisDdpBenchmark.RunAsync(irisFixture, irisOutput);
    return 0;
}

if (args is ["--ddp-ptb-cpu", var ptbDirectory])
{
    await LanguageModelDdpBenchmark.RunAsync(ptbDirectory, transformer: false);
    return 0;
}

if (args is ["--ddp-wikitext-cpu", var wikiDirectory])
{
    await LanguageModelDdpBenchmark.RunAsync(wikiDirectory, transformer: true);
    return 0;
}

if (args is [var rankWorkload, var corpusDirectory, var rankText, var portText, "--device", var rankDevice] &&
    rankWorkload is "--ddp-ptb-rank" or "--ddp-wikitext-rank" && rankDevice is "cpu" or "cuda")
{
    if (!int.TryParse(rankText, out int gpuRank) || gpuRank is < 0 or > 1 ||
        !int.TryParse(portText, out int port) || port is < 1 or > 65534)
        throw new ArgumentException("Expected rank 0 or 1 and a TCP base port from 1 to 65534.");
    await LanguageModelDdpBenchmark.RunAsync(corpusDirectory, rankWorkload == "--ddp-wikitext-rank", gpuRank, port, rankDevice == "cuda");
    return 0;
}

if (args is ["--ddp-cifar-cpu", var cifarDirectory])
{
    await CifarDdpBenchmark.RunAsync(cifarDirectory);
    return 0;
}

if (args is ["--ddp-cifar-cpu-probe", var cifarProbeDirectory])
{
    await CifarDdpBenchmark.ProbeAsync(cifarProbeDirectory);
    return 0;
}

var benchOptions = BenchmarkOptions.Parse(args);
if (benchOptions.LstmNumerics is not null)
{
    var lstm = new AiDotNetLstmModel(benchOptions.Seed);
    lstm.AttachFixture(benchOptions).WriteNumerics(lstm);
    return 0;
}
if (benchOptions.VerifyStep1Dir is { } referenceDir)
{
    // Step-1 equivalence (pytorch/export_reference.py writes the inputs): same weights, same batch, then
    // compare logits before and after one training step. Exit non-zero on any failure.
    var backend = new AiDotNetTensorBackend(benchOptions.Seed);
    var allPass = true;
    var anyVerdict = false;
    foreach (var name in benchOptions.Models)
    {
        if (backend.Create(name) is not AiDotNetBenchmarkModel { HasStep1Twin: true } verifiable)
        {
            Console.WriteLine($"[step1] {name}: no PyTorch twin to verify against");
            continue;
        }
        var result = verifiable.VerifyStep1(referenceDir, name);
        Console.WriteLine($"[step1] {result}");
        if (result.DiagnosticOnly) continue;
        anyVerdict = true;
        allPass &= result.Pass;
    }
    // Exit 2 when every result was diagnostic-only (AIDOTNET_PARITY_TRAIN_STEPS > 1): no verdict, so no success.
    return !anyVerdict ? 2 : allPass ? 0 : 1;
}
// Diagnostic: AIDOTNET_BENCH_READBACK_SITES=1 records every device-to-host copy's call site and prints the busiest.
bool readbackSites = Environment.GetEnvironmentVariable("AIDOTNET_BENCH_READBACK_SITES") == "1";
// GpuLaunchProbe is internal to AiDotNet.Tensors, so through reflection, and resolved only when the diagnostic is on:
// a Tensors build without it still benchmarks.
var probe = readbackSites
    ? typeof(AiDotNet.Tensors.Engines.DirectGpuTensorEngine).Assembly
        .GetType("AiDotNet.Tensors.Engines.DirectGpu.GpuLaunchProbe", throwOnError: true)!
    : null;
if (probe is not null) probe.GetProperty("CaptureReadbackSites")!.SetValue(null, true);
var report = new BenchmarkRunner(benchOptions).Run();
if (probe is not null)
    foreach (var site in ((string[])probe.GetProperty("ReadbackSites")!.GetValue(null)!)
                 .OrderByDescending(s => long.Parse(s.Substring(0, s.IndexOf('x')))).Take(25))
        Console.Error.WriteLine("[readback] " + site);
var outputPath = Path.GetFullPath(benchOptions.OutputPath);
Directory.CreateDirectory(Path.GetDirectoryName(outputPath)!);
File.WriteAllText(outputPath, JsonSerializer.Serialize(report, JsonOptions.Default));
Console.WriteLine($"Benchmark report written to {outputPath}");

if (fusedDiag)
{
    // Answer "did compiled fused training actually run, and if not, why?" from a
    // single run. A step count of 0 with a captured fallback exception is the
    // signature of the "compiled does nothing" failure mode: the FIRST fused
    // step fell back (silently, reason often null when the Tensors plan refuses
    // the model), which sticky-disables the path for the rest of the session.
    var fusedSteps = AiDotNet.Training.CompiledTapeTrainingStep<float>.GetFusedStepCount();
    var lastFallback = AiDotNet.Training.CompiledTapeTrainingStep<float>.GetLastFallbackException();
    Console.WriteLine($"[bench] fused training steps that engaged: {fusedSteps}");
    Console.WriteLine(lastFallback is null
        ? "[bench] last fused-fallback exception: (none captured)"
        : $"[bench] last fused-fallback exception: {lastFallback.GetType().FullName}: {lastFallback.Message}");
}
return 0;

internal sealed record BenchmarkOptions(
    string[] Models,
    int Epochs,
    int TrainBatches,
    int BatchSize,
    int InferenceIterations,
    int WarmupIterations,
    int WarmupMinMs,
    int Seed,
    string OutputPath,
    string? VerifyStep1Dir,
    int[] InferenceBatchSizes,
    string? HifiGanFixture,
    bool RequireMatchedWorkload,
    string? HifiGanWorkloadReceipt,
    string? LstmFixture = null,
    string? LstmWorkloadReceipt = null,
    string? LstmNumerics = null,
    string Precision = "fp32",
    // Large-data mode: train whole epochs over a scale/prepare_data.py dataset instead of synthetic batches.
    string? DataDir = null)
{
    public static BenchmarkOptions Parse(string[] args)
    {
        // Convert --key value command-line pairs into a simple lookup table so
        // individual options can fall back to sensible defaults when omitted.
        var map = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        for (var i = 0; i < args.Length - 1; i += 2)
        {
            if (args[i].StartsWith("--", StringComparison.Ordinal)) map[args[i][2..]] = args[i + 1];
        }

        static int Int(Dictionary<string, string> map, string key, int fallback) =>
            map.TryGetValue(key, out var value) && int.TryParse(value, out var parsed) ? parsed : fallback;

        var models = map.GetValueOrDefault("models", "mlp,cnn,lstm,transformer")
            .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        string? fixturePath = map.GetValueOrDefault("hifigan-fixture");
        bool requireMatched = bool.Parse(map.GetValueOrDefault("require-matched-workload", "false"));
        string? lstmFixture = map.GetValueOrDefault("lstm-fixture");
        if (requireMatched && string.IsNullOrWhiteSpace(fixturePath) && string.IsNullOrWhiteSpace(lstmFixture))
            throw new ArgumentException("Matched mode requires an explicit shared workload fixture.");
        if (lstmFixture is not null && (fixturePath is not null || models.Length != 1 || models[0] != "lstm"))
            throw new ArgumentException("The shared LSTM fixture requires only the LSTM row.");
        if (lstmFixture is null && (map.ContainsKey("lstm-numerics") || map.ContainsKey("lstm-workload-receipt")))
            throw new ArgumentException("LSTM evidence requires its explicit fixture.");
        if (fixturePath is not null && (models.Length != 1 || models[0] != "hifigan-v1"))
            throw new ArgumentException("The shared fixture requires the single full HiFi row.");
        if (fixturePath is null && map.ContainsKey("hifigan-workload-receipt"))
            throw new ArgumentException("A workload receipt requires the shared fixture.");


        return new BenchmarkOptions(
            models,
            Int(map, "epochs", 3),
            Int(map, "train-batches", 20),
            Int(map, "batch-size", 64),
            Int(map, "inference-iterations", 100),
            Int(map, "warmup-iterations", 10),
            Int(map, "warmup-min-ms", 1000),
            Int(map, "seed", 1234),
            map.GetValueOrDefault("output", "results/aidotnet.json"),
            map.GetValueOrDefault("verify-step1"),
            map.GetValueOrDefault("inference-batches", "1,8,32,128")
                // Empty entries are rejected, not dropped, so a mistyped list fails here as it does in benchmark.py.
                .Split(',', StringSplitOptions.TrimEntries)
                .Select(ParsePositiveBatch).ToArray(), fixturePath, requireMatched,
            map.GetValueOrDefault("hifigan-workload-receipt"), lstmFixture, map.GetValueOrDefault("lstm-workload-receipt"),
            map.GetValueOrDefault("lstm-numerics"),
            Precision: ParsePrecision(map.GetValueOrDefault("precision", "fp32")),
            DataDir: map.GetValueOrDefault("data"));
    }

    // --precision: fp32 (default) or bf16, the training step under autocast as benchmark.py's twin runs it under
    // torch.autocast. fp16 needs loss scaling in both arms (GradScaler in the twin), which neither wires yet.
    private static string ParsePrecision(string text) => text.Trim().ToLowerInvariant() switch
    {
        "fp32" => "fp32",
        "bf16" => "bf16",
        "fp16" => throw new ArgumentException("--precision fp16 needs loss scaling in both arms; not wired yet."),
        _ => throw new ArgumentException($"--precision must be fp32 or bf16; got '{text}'."),
    };

    private static int ParsePositiveBatch(string text)
    {
        if (!int.TryParse(text, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out int batch))
        {
            throw new ArgumentException($"--inference-batches must be comma-separated positive integers; got '{text}'.");
        }
        if (batch <= 0)
        {
            throw new ArgumentException($"--inference-batches values must be positive; got {batch}.");
        }
        return batch;
    }
}

internal sealed class BenchmarkRunner(BenchmarkOptions options)
{
    public BenchmarkReport Run()
    {
        // Create each requested model, measure its training and inference
        // phases, and collect those measurements into one framework-level report.
        HifiBenchmarkFixture? sharedFixture = null;
        var factory = new AiDotNetTensorBackend(options.Seed);
        var results = new List<ModelReport>();
        // ScaleBench.Train applies no autocast, so a bf16 request would train in fp32 while the
        // report claimed bf16. Refuse it rather than record a precision that did not run.
        if (options.DataDir is not null && options.Precision != "fp32")
            throw new ArgumentException("--data supports only --precision fp32: large-data training applies no autocast.");
        using var dataset = options.DataDir is null ? null : new ScaleDataset(options.DataDir);
        foreach (var modelName in options.Models)
        {
            var pilot = modelName.ToLowerInvariant() switch
            {
                "deep-coral" => "DeepCoralClassifier",
                "emoti-voice-style" => "emoti-voice-style (stage)",
                "mask-gct-duration" => "mask-gct-duration (stage)",
                "vevo-text-to-content-style" => "vevo-text-to-content-style (stage)",
                "pheme-text-to-semantic" => "pheme-text-to-semantic (stage)",
                "medical-sam2" => "MedicalSAM2",
                _ => null,
            };
            if (pilot is not null && (options.Seed < 0 || options.Precision != "fp32" || dataset is not null))
                throw new ArgumentException($"{modelName} requires a nonnegative seed, FP32, and its paired numeric fixture.");
            if (dataset is not null)
            {
                Console.WriteLine($"[bench] {modelName}: building network…");
                var scaleModel = factory.Create(modelName);
                var shape = scaleModel.SampleShape ?? throw new NotSupportedException($"{modelName} has no large-data mode");
                Console.WriteLine($"[bench] {modelName}: {options.Epochs} epochs over {dataset.Name} ({dataset.TrainSamples:N0} samples, batch {options.BatchSize}, {scaleModel.ParameterCount} params)…");
                var scale = ScaleBench.Train(scaleModel, shape, dataset, options.Epochs, options.BatchSize, options.Seed);
                results.Add(new ModelReport(modelName, "AiDotNetNeuralNetwork", BenchStats.DeviceName, scaleModel.ParameterCount, null, [], scale));
                continue;
            }
            var modelStart = Stopwatch.StartNew();
            Console.WriteLine($"[bench] {modelName}: building network…");
            BenchmarkPhaseTelemetry.Mark(modelName, "construction");
            if (options.HifiGanFixture is not null)
                sharedFixture = new HifiBenchmarkFixture(options.HifiGanFixture, options.Epochs, options.TrainBatches,
                    options.BatchSize, options.Seed, options.InferenceBatchSizes,
                    options.HifiGanWorkloadReceipt ?? (options.OutputPath + ".workload.json"));
            var model = sharedFixture is null ? factory.Create(modelName)
                : new AiDotNetTensorBackend(options.Seed, sharedFixture).Create(modelName);
            var lstmFixture = options.LstmFixture is null ? null : ((AiDotNetLstmModel)model).AttachFixture(options);
            BenchmarkPhaseTelemetry.Mark(modelName, "construction-complete");
            Console.WriteLine($"[bench] {modelName}: training ({options.Epochs}e × {options.TrainBatches}b × {options.BatchSize}bs, {model.ParameterCount} params)…");
            TrainingReport? training = null;
            if (model.IsInferenceOnly)
            {
                Console.WriteLine($"[bench] {modelName}: inference-only, no training report; running inference…");
            }
            else
            {
                BenchmarkPhaseTelemetry.Mark(modelName, "training-prepare");
                training = BenchmarkTraining(model, modelName);
                BenchmarkPhaseTelemetry.Mark(modelName, "training-complete");
                Console.WriteLine($"[bench] {modelName}: training done in {training.TotalSeconds:F2}s; running inference…");
            }
            var inference = BenchmarkInference(model, modelName);
            lstmFixture?.Complete();
            BenchmarkPhaseTelemetry.Mark(modelName, "complete");
            modelStart.Stop();
            Console.WriteLine($"[bench] {modelName}: complete in {modelStart.Elapsed.TotalSeconds:F2}s");
            results.Add(new ModelReport(modelName, pilot ?? "AiDotNetNeuralNetwork",
                BenchStats.DeviceName, model.ParameterCount, training, inference));
        }

        sharedFixture?.Complete();

        return new BenchmarkReport(
            "AiDotNet",
            Environment.Version.ToString(),
            RunEnvironmentProbe.Capture(),
            AiDotNetProbe.Describe(),
            results, options);
    }

    private TrainingReport BenchmarkTraining(IBenchmarkModel model, string modelName)
    {
        if (model is DeepCoralBench coral) return coral.Train(options, modelName);

        // Track per-epoch duration plus the synthetic data-loading and gradient
        // phases, while a background monitor samples process resources.
        var epochSeconds = new List<double>();
        var gradientSeconds = new List<double>();
        var dataSeconds = new List<double>();
        double? firstLoss = null;

        // Batches are generated BEFORE the timed epochs (the PyTorch twin does the same) so epoch
        // time is pure training: our managed CPU RNG and their on-device randn cost very different
        // amounts, and that difference says nothing about either framework's training step.
        var batches = new List<(Tensor<float> Input, Tensor<float> Label)>(options.TrainBatches);
        for (var batch = 0; batch < options.TrainBatches; batch++)
        {
            var dataTimer = Stopwatch.StartNew();
            model.LoadSyntheticBatch(options.BatchSize);
            var current = model.CurrentBatch;
            // The twin builds every batch on its device before the timed epochs (make_batch's .to(device), randn on
            // the device); on a GPU run ours are placed there too, so no step pays a host-to-device upload it doesn't.
            // The upload is data time, as the twin's .to(device) and synchronize are.
            if (BenchStats.DeviceName == "cuda")
            {
                current.Input.Gpu();
                current.Label.Gpu();
                BenchStats.SynchronizeDevice();
            }
            dataTimer.Stop();
            dataSeconds.Add(dataTimer.Elapsed.TotalSeconds);
            batches.Add(current);
        }

        // The total and the resource window start once the batch pool exists, as the twin's start_total and its
        // ResourceMonitor (peak stats reset there) do: both cover the training phase with the pool resident.
        var total = Stopwatch.StartNew();
        using var monitor = ResourceMonitor.Start();

        // The training steps under autocast for --precision bf16 (inference stays FP32 in both arms). Only a GPU engine
        // narrows under AutocastScope; on the CPU this arm would run FP32 while the twin's torch.autocast runs bf16.
        if (options.Precision == "bf16" && BenchStats.DeviceName != "cuda")
            throw new ArgumentException("--precision bf16 needs --device cuda: the CPU engine does not run autocast.");
        using var autocast = options.Precision == "bf16"
            ? new AiDotNet.Tensors.Engines.Gpu.AutocastScope(AiDotNet.Tensors.Engines.Gpu.PrecisionMode.BFloat16)
            : null;
        for (var epoch = 0; epoch < options.Epochs; epoch++)
        {
            // PROFILE_RANGE=1 brackets the LAST epoch with cuProfilerStart/Stop, so
            // `nsys profile --capture-range=cudaProfilerApi` records steady-state steps only (the twin does the same).
            var profileEpoch = BenchStats.ProfileRangeRequested && epoch == options.Epochs - 1;
            if (profileEpoch) { BenchStats.SynchronizeDevice(); BenchStats.ProfilerStart(); }
            BenchmarkPhaseTelemetry.Mark(modelName, $"training-epoch-{epoch}");
            var epochTimer = Stopwatch.StartNew();
            for (var batch = 0; batch < options.TrainBatches; batch++)
            {
                model.CurrentBatch = batches[batch];

                // One training step = one forward + backward + optimizer update (Train), exactly what the
                // PyTorch twin times. A separate Predict here made every AiDotNet step do two forwards.
                var gradientTimer = Stopwatch.StartNew();
                model.Backward();
                gradientTimer.Stop();
                // The first step's loss is read once, in the untimed-for-steady-state epoch 0, as proof the step trains.
                firstLoss ??= model.LastLoss;
                if (model.ReportsGradientTime) gradientSeconds.Add(gradientTimer.Elapsed.TotalSeconds);
                model.Step();
                if (Environment.GetEnvironmentVariable("BENCH_MEMSTEP") == "1")
                {
                    BenchStats.SynchronizeDevice();
                    long live = AiDotNet.Tensors.Engines.DirectGpu.GpuMemoryTracker.LiveBytes;
                    long peak = AiDotNet.Tensors.Engines.DirectGpu.GpuMemoryTracker.PeakBytes;
                    GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect();
                    BenchStats.SynchronizeDevice();
                    Console.WriteLine($"[memstep] step {batch}: live {live / 1048576.0:F0} MB, peak {peak / 1048576.0:F0} MB, live after GC {AiDotNet.Tensors.Engines.DirectGpu.GpuMemoryTracker.LiveBytes / 1048576.0:F0} MB");
                    AiDotNet.Tensors.Engines.DirectGpu.GpuMemoryTracker.ResetPeak();
                }
            }
            BenchStats.SynchronizeDevice();
            epochTimer.Stop();
            if (profileEpoch) BenchStats.ProfilerStop();
            epochSeconds.Add(epochTimer.Elapsed.TotalSeconds);
            BenchmarkPhaseTelemetry.Mark(modelName, $"training-epoch-{epoch}-complete");
        }

        total.Stop();
        // Steady-state training time excludes epoch 0 (JIT/autotune warmup). With a
        // single epoch there is no steady state to report, so fall back to it.
        var steadyEpochs = epochSeconds.Count > 1 ? epochSeconds.Skip(1).ToList() : epochSeconds;
        var steadySorted = steadyEpochs.OrderBy(x => x).ToList();
        return new TrainingReport(
            epochSeconds.Select(Round6).ToArray(),
            Round6(total.Elapsed.TotalSeconds),
            Round6(steadyEpochs.Count == 0 ? 0 : steadyEpochs.Average()),
            Round6(BenchStats.Quantile(steadySorted, 0.5)),
            Round6(BenchStats.Quantile(steadySorted, 0.25)),
            Round6(BenchStats.Quantile(steadySorted, 0.75)),
            options.TrainBatches,
            Round6(gradientSeconds.Count == 0 ? 0 : gradientSeconds.Average()),
            Round6(dataSeconds.Count == 0 ? 0 : dataSeconds.Average()),
            monitor.Summary(),
            firstLoss,
            model.LastLoss);
    }

    private List<InferenceReport> BenchmarkInference(IBenchmarkModel model, string modelName)
    {
        // Measure inference at multiple batch sizes so the report captures both
        // latency and throughput behavior under different request shapes.
        var reports = new List<InferenceReport>();
        var process = Process.GetCurrentProcess();
        foreach (var batchSize in options.InferenceBatchSizes)
        {
            BenchmarkPhaseTelemetry.Mark(modelName, $"inference-b{batchSize}-prepare");
            model.LoadSyntheticBatch(batchSize);
            BenchmarkPhaseTelemetry.Mark(modelName, $"inference-b{batchSize}-warmup");

            // Warmup iterations prime JIT compilation and tensor internals before
            // steady-state measurements are recorded. A count alone is not enough: .NET runs a method as
            // unoptimized tier-0 code until it has been called 30 times AND no new tier-0 code has run for 100 ms,
            // so 10 calls of a 0.1 ms forward (1 ms) timed tier-0 code for whichever batch ran first (#2386:
            // b1/b8 read 3-4x slower first than after a b128 pass). Also warm for at least --warmup-min-ms.
            var warmup = new List<double>();
            var warmupClock = Stopwatch.StartNew();
            for (var i = 0; i < options.WarmupIterations || warmupClock.Elapsed.TotalMilliseconds < options.WarmupMinMs; i++)
            {
                var timer = Stopwatch.StartNew();
                model.Forward();
                BenchStats.SynchronizeDevice();
                timer.Stop();
                warmup.Add(timer.Elapsed.TotalSeconds);
            }

            // RSS via Process.WorkingSet64 mirrors the PyTorch side's
            // psutil rss (whole-process resident set incl. native allocs),
            // so both report the same kind of memory number.
            process.Refresh();
            BenchmarkPhaseTelemetry.Mark(modelName, $"inference-b{batchSize}-steady");
            var peakBefore = process.WorkingSet64 / 1024d / 1024d;
            var steady = new List<double>(options.InferenceIterations);

            // Steady-state latency: a TIGHT loop timing only model.Forward(). Do NOT
            // sample process memory inside this loop — Process.Refresh()/WorkingSet64 is
            // a per-call syscall that also allocates, and its GC churn fires during a
            // later timed Forward, inflating the mean and especially p95 (it made the
            // CNN read ~740 µs / p95 1.1 ms vs a clean ~270 µs steady state). RSS is a
            // whole-process resident-set figure that barely moves per inference, so
            // sampling it once after the loop is sufficient for the report.
            // PROFILE_INFERENCE_BATCH=<n> brackets the last two steady forwards at batch n with cuProfilerStart/Stop,
            // so `ncu --profile-from-start off` (or nsys --capture-range=cudaProfilerApi) sees only steady inference.
            bool profileInference = BenchStats.ProfileInferenceBatch == batchSize;
            for (var i = 0; i < options.InferenceIterations; i++)
            {
                if (profileInference && i == options.InferenceIterations - 2) { BenchStats.SynchronizeDevice(); BenchStats.ProfilerStart(); }
                var timer = Stopwatch.StartNew();
                model.Forward();
                BenchStats.SynchronizeDevice();
                timer.Stop();
                steady.Add(timer.Elapsed.TotalSeconds);
            }
            if (profileInference) BenchStats.ProfilerStop();
            BenchmarkPhaseTelemetry.Mark(modelName, $"inference-b{batchSize}-complete");
            process.Refresh();
            var peak = Math.Max(peakBefore, process.WorkingSet64 / 1024d / 1024d);
            var totalSteady = steady.Sum();
            // p95 latency (symmetric with the PyTorch side): robust to the
            // rig-contention noise that swings the mean. The Tensors perf gate is
            // p95(ours) < median(PyTorch).
            var steadySorted = steady.OrderBy(x => x).ToList();
            int p95Idx = Math.Min(steadySorted.Count - 1, (int)Math.Round(0.95 * (steadySorted.Count - 1)));
            reports.Add(new InferenceReport(
                batchSize,
                Round6(warmup.Average()),
                Math.Round(steady.Average() * 1000d, 3),
                Math.Round(steadySorted[p95Idx] * 1000d, 3),
                Math.Round(BenchStats.Quantile(steadySorted, 0.5) * 1000d, 3),
                Math.Round(BenchStats.Quantile(steadySorted, 0.25) * 1000d, 3),
                Math.Round(BenchStats.Quantile(steadySorted, 0.75) * 1000d, 3),
                Math.Round((double)options.InferenceIterations * batchSize / totalSteady, 3),
                Math.Round(peak, 3)));
        }
        return reports;
    }

    private static double Round6(double value) => Math.Round(value, 6);
}

internal interface IBenchmarkModel
{
    long ParameterCount { get; }
    void LoadSyntheticBatch(int batchSize);
    void Forward();
    void Backward();
    void Step();
    /// <summary>
    /// True for a forward-only model: it has no training step, so it gets no training report rather than one that
    /// times batch replay around empty Backward/Step calls.
    /// </summary>
    bool IsInferenceOnly => false;
    /// <summary>
    /// False for a row whose Backward returns with device work still outstanding and whose PyTorch twin reports no
    /// gradient breakdown: the host time of the call is then a submission time, not a gradient time, and is not
    /// reported as one. The synchronized epoch time is unaffected.
    /// </summary>
    bool ReportsGradientTime => true;
    /// <summary>The loss of the most recent training step, or null for a model with no training step.</summary>
    double? LastLoss => null;
    /// <summary>The batch the next Forward/Backward consumes; settable so the training loop can replay pre-generated batches.</summary>
    (Tensor<float> Input, Tensor<float> Label) CurrentBatch { get; set; }
    /// <summary>The per-sample input shape a classifier reads in large-data mode, or null for a row without that mode.</summary>
    int[]? SampleShape => null;
    /// <summary>The model's outputs for an input batch, in inference mode (large-data mode scores the test split with it).</summary>
    Tensor<float> Predict(Tensor<float> input) => throw new NotSupportedException("This row has no large-data mode");
}

internal sealed class AiDotNetTensorBackend(int seed, HifiBenchmarkFixture? hifiFixture = null)
{
    public AiDotNetTensorBackend(int seed) : this(seed, null) { }

    // Each model constructs the real AiDotNet neural-network class with
    // paper-matched layer shapes so the comparison is real-Conv2D vs
    // real-Conv2D, real-LSTM vs real-LSTM, etc. — not "PyTorch real model vs
    // AiDotNet MLP". The shapes mirror pytorch/benchmark.py exactly.
    public IBenchmarkModel Create(string model) => model.ToLowerInvariant() switch
    {
        // PyTorch: nn.Sequential(Linear(784,512), ReLU, Linear(512,128), ReLU, Linear(128,10)).
        "mlp" => new AiDotNetMlpModel(seed),
        // PyTorch: Conv2d(1,16,3,pad=1)+ReLU+MaxPool(2)+Conv2d(16,32,3,pad=1)+ReLU+AdaptiveAvgPool((4,4))+Linear(512,10).
        "cnn" => new AiDotNetCnnModel(seed),
        // PyTorch: nn.LSTM(input=32, hidden=64) + Linear(64, 10). Input [B, 32, 32].
        "lstm" => new AiDotNetLstmModel(seed),
        // PyTorch: Linear(32,64) + 2× TransformerEncoderLayer(d_model=64,nhead=4,dim_ff=128) + mean(seq) + Linear(64,10).
        "transformer" => new AiDotNetTransformerModel(seed),
        // Fused-primitive INFERENCE path: same 784->512->128->10 ReLU MLP, but
        // routed explicitly through the IEngine.MlpForward fused kernel. With
        // PR #1469's FeedForwardNeuralNetwork.Predict wiring, the plain "mlp"
        // model should now ALSO hit this kernel through Predict() — compare the
        // two rows to confirm the high-level path no longer leaves perf on the table.
        "mlp-fused" => new AiDotNetMlpFusedModel(seed),
        // GRU(input=32, hidden=64) + last-timestep slice + Linear(64, 10). Input [B, 32, 32].
        "gru" => new AiDotNetGruModel(seed),
        // Production vision families at CIFAR shape [3, 32, 32], 10 classes. The twins are the torchvision
        // definitions of the same architectures (benchmark.py), so these rows compare the standard model
        // against the standard model; each report records both parameter counts.
        "resnet18" => new AiDotNetVisionModel(seed, VisionFamily.ResNet18),
        "resnet50" => new AiDotNetVisionModel(seed, VisionFamily.ResNet50),
        "vgg11" => new AiDotNetVisionModel(seed, VisionFamily.Vgg11),
        "mobilenetv2" => new AiDotNetVisionModel(seed, VisionFamily.MobileNetV2),
        "densenet121" => new AiDotNetVisionModel(seed, VisionFamily.DenseNet121),
        // ViT at [3, 32, 32], patch 4, d=192, 6 layers, 3 heads, MLP 768 (a ViT-Tiny width).
        "vit" => new AiDotNetVisionModel(seed, VisionFamily.VisionTransformer),
        // Graph classification over one fixed 32-node graph (benchmark.py's kipf_graph): 2x GCN(16->64->64, ReLU)
        // + mean over nodes + Linear(64, 10). Input [B, 32 nodes, 16 features].
        "gcn" => new AiDotNetGcnModel(seed),
        "deep-coral" => new DeepCoralBench(seed),
        "emoti-voice-style" => new EmotiVoiceBench(seed),
        "mask-gct-duration" => new MaskGctBench(seed),
        "vevo-text-to-content-style" => new VevoBench(seed),
        "pheme-text-to-semantic" => new PhemeBench(seed),
        "medical-sam2" => new MedicalSam2Bench(seed),
        // A small causal decoder LM: Embedding(512, 128) + 2x pre-RMSNorm block (causal MHA 4 heads, GELU FFN 512) +
        // RMSNorm + Linear(128, 512), next-token loss over 64 positions.
        "decoder-lm" => new AiDotNetDecoderLmModel(seed),
        // DDPM (Ho et al. 2020): the shipped DDPMModel's CIFAR-10 U-Net on [3, 32, 32], noise-prediction MSE (FamilyRows.cs).
        "ddpm" => new AiDotNetDdpmModel(seed),
        "whisper-tiny" => new AiDotNetWhisperTinyModel(seed),
        "faster-rcnn" => new AiDotNetFasterRcnnModel(seed),
        // Time-series forecasting at the ETT shape (96-step lookback, 24-step horizon, 7 channels), TimeSeriesRows.cs.
        "informer" => new AiDotNetTimeSeriesModel(seed, TimeSeriesFamily.Informer),
        "autoformer" => new AiDotNetTimeSeriesModel(seed, TimeSeriesFamily.Autoformer),
        "deepar" => new AiDotNetTimeSeriesModel(seed, TimeSeriesFamily.DeepAR),
        "nbeats" => new AiDotNetTimeSeriesModel(seed, TimeSeriesFamily.NBeats),
        // More shipped families (MoreFamilyRows.cs): EfficientNet-B0 at CIFAR [3, 32, 32]; Kingma & Welling's MNIST VAE;
        // Velickovic et al.'s Cora GAT (batch size 1: one sample is the whole graph); Radford et al.'s 64x64 DCGAN.
        "efficientnet-b0" => new AiDotNetEfficientNetB0Model(seed),
        "vae" => new AiDotNetVaeModel(seed),
        "gat" => new AiDotNetGatModel(seed),
        "dcgan" => new AiDotNetDcganModel(seed),
        // Audio and speech (AudioRows.cs): PANNs CNN14 on 10 s AudioSet log-mel clips [1001, 64]; wav2vec 2.0 BASE CTC
        // fine-tuning on 2 s of raw 16 kHz audio; HiFi-GAN V1's GAN step on an 8192-sample segment (batch size 1).
        "panns-cnn14" => new AiDotNetPannsCnn14Model(seed),
        "wav2vec2-base" => new AiDotNetWav2Vec2BaseModel(seed),
        "hifigan-v1" => new AiDotNetHifiGanV1Model(seed, hifiFixture),
        // Tabular networks on an Adult-sized table of 14 columns (TabularRows.cs).
        "ft-transformer" => new AiDotNetTabularModel(seed, TabularFamily.FTTransformer),
        "autoint" => new AiDotNetTabularModel(seed, TabularFamily.AutoInt),
        "gandalf" => new AiDotNetTabularModel(seed, TabularFamily.Gandalf),
        _ => throw new ArgumentException($"Unknown model '{model}'.")
    };
}

/// <summary>
/// Base for the benchmark models. Centralises the IBenchmarkModel contract so
/// each subclass only declares its architecture + input shape. Training runs
/// through AiDotNet's real <c>NeuralNetworkBase.Train</c> (forward + GradientTape
/// backward + optimizer step under the covers); inference runs through real
/// <c>NeuralNetworkBase.Predict</c>.
/// </summary>
internal abstract class AiDotNetBenchmarkModel : IBenchmarkModel
{
    /// <summary>The identity activation, typed so the layer constructor overload is unambiguous.</summary>
    protected static IActivationFunction<float>? NoActivation => null;

    protected readonly Random Random;
    protected readonly NeuralNetworkBase<float> Network;
    protected Tensor<float> Input = Tensor<float>.Empty();
    protected Tensor<float> Label = Tensor<float>.Empty();

    public (Tensor<float> Input, Tensor<float> Label) CurrentBatch
    {
        get => (Input, Label);
        set => (Input, Label) = value;
    }

    protected AiDotNetBenchmarkModel(int seed)
    {
        Random = new Random(seed);
        Network = BuildNetwork();
        // Same optimizer as the PyTorch twin (torch.optim.AdamW defaults, lr 1e-3). Families differ in which
        // constructor parameter takes an optimizer (LSTM takes none), so it is pinned uniformly here.
        // AIDOTNET_PARITY_OPTIMIZER (run_matrix.py --optimizer) selects the optimizer row; the default is the AdamW twin.
        // AIDOTNET_PARITY_LR overrides the row's learning rate (tuning sweeps); AIDOTNET_PARITY_EW_NS=0 selects the
        // exact-write all-Cholesky inverse-refresh arm; AIDOTNET_PARITY_EW_ETA overrides exact-write's write strength.
        double? lrOverride = double.TryParse(Environment.GetEnvironmentVariable("AIDOTNET_PARITY_LR"),
            System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var lrValue) ? lrValue : null;
        Network.SetBaseTrainOptimizer(Environment.GetEnvironmentVariable("AIDOTNET_PARITY_OPTIMIZER") switch
        {
            "exactwrite" => new ExactWriteOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new ExactWriteOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    InitialLearningRate = lrOverride ?? 1e-3,
                    WeightDecay = 0.01,
                    UseNewtonSchulzRefresh = Environment.GetEnvironmentVariable("AIDOTNET_PARITY_EW_NS") != "0",
                    Eta = double.TryParse(Environment.GetEnvironmentVariable("AIDOTNET_PARITY_EW_ETA"),
                        System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out var eta) ? eta : 0.3,
                })
            { StepGraphsEnabled = Environment.GetEnvironmentVariable("AIDOTNET_PARITY_STEP_GRAPHS") != "0" },
            // Muon steps its non-orthogonalized parameters (biases, embeddings, the output head) with its auxiliary AdamW
            // at the same learning rate and weight decay; the PyTorch twin (benchmark.py MuonWithAdamW) uses the same
            // routing, learning rate, weight decay, betas and epsilon for that partition.
            "muon" => new MuonOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new MuonOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = lrOverride ?? 0.02, WeightDecay = 0.01 }),
            _ => new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    InitialLearningRate = lrOverride ?? 1e-3,
                    Beta1 = 0.9,
                    Beta2 = 0.999,
                    Epsilon = 1e-8,
                    WeightDecay = 0.01,
                }),
        });

        // Materialize lazy layers BEFORE counting parameters (issue #1566 item 1).
        // Some layers — notably MultiHeadAttentionLayer — allocate their weight
        // tensors on first forward, so GetParameters() at construction UNDERCOUNTS:
        // the Transformer's attention Q/K/V/O projections (~33 K params) don't exist
        // yet, making it report ~half its true size (35 K vs PyTorch's ~69.7 K) and
        // invalidating the parameter-matched comparison. One forward pass forces the
        // lazy allocation so the recorded count is the real, PyTorch-comparable size.
        LoadSyntheticBatch(1);
        Forward();
        // Trainable parameters only, as benchmark.py counts them (requires_grad): GetParameters also carries buffers
        // such as batch normalization's running statistics, which made every BatchNorm row read larger than PyTorch.
        ParameterCount = Network.TrainableParameterCount;
    }

    public long ParameterCount { get; }

    protected abstract NeuralNetworkBase<float> BuildNetwork();
    protected abstract int[] InputShapePerSample { get; }   // shape WITHOUT batch dim
    public int[]? SampleShape => InputShapePerSample;
    public Tensor<float> Predict(Tensor<float> input) => Network.Predict(input);
    protected abstract int OutputClasses { get; }

    /// <summary>The PyTorch twin's module prefix for each parameter-bearing layer, in layer order (benchmark.py names).</summary>
    protected abstract IReadOnlyList<string> PyTorchModulePrefixes { get; }

    /// <summary>True when Predict returns class probabilities rather than logits (Transformer re-applies softmax when
    /// its head emits logits); the step-1 check then compares in probability space.</summary>
    protected virtual bool PredictReturnsProbabilities => false;

    /// <summary>False for a row measured against torchvision's definition of the architecture rather than a
    /// layer-for-layer twin: there is no weight map, so the step-1 check has nothing to load.</summary>
    public virtual bool HasStep1Twin => true;

    /// <summary>
    /// Loads the twin's initial weights, then checks this network computes what PyTorch computed on the reference
    /// batch: the logits at the initial weights (forward + weights), and the change in logits after one Train step
    /// (backward + clip + AdamW). The step check compares the logit DELTA by cosine and relative error, because the
    /// first Adam step moves every weight by ~lr·sign(g): its magnitude says little, its direction says everything.
    /// </summary>
    public Step1Result VerifyStep1(string referenceDir, string name)
    {
        // AIDOTNET_PARITY_LAYERS=1: list the layer stack, to pair it with the twin's module prefixes.
        if (Environment.GetEnvironmentVariable("AIDOTNET_PARITY_LAYERS") == "1")
            foreach (var layer in Network.Layers)
                Console.WriteLine($"[step1] {name} layer {layer.GetType().Name.Split('`')[0]} tensors={(layer is AiDotNet.NeuralNetworks.Layers.LayerBase<float> lb ? lb.GetTrainableParameters().Count : -1)} params={layer.ParameterCount}");
        var weights = AiDotNet.Agentic.Models.Local.SafetensorsReader.Read(
            File.ReadAllBytes(Path.Combine(referenceDir, $"{name}.weights.safetensors")));
        AiDotNet.Agentic.Models.Local.PyTorchStateDictImporter.Import(Network, weights, PyTorchModulePrefixes);

        var reference = AiDotNet.Agentic.Models.Local.SafetensorsReader.Read(
            File.ReadAllBytes(Path.Combine(referenceDir, $"{name}.reference.safetensors")));
        var x = reference.ReadAsDouble("x").Select(v => (float)v).ToArray();
        var classes = reference.ReadAsDouble("y");
        var batch = classes.Length;
        var input = new Tensor<float>(x, new[] { batch }.Concat(InputShapePerSample).ToArray());
        var label = new float[batch * OutputClasses];
        for (var b = 0; b < batch; b++) label[b * OutputClasses + (int)classes[b]] = 1f;
        var labels = new Tensor<float>(label, [batch, OutputClasses]);

        var ref0 = reference.ReadAsDouble("logits0");
        var ref1 = reference.ReadAsDouble("logits1");
        if (PredictReturnsProbabilities)
        {
            ref0 = SoftmaxRows(ref0, OutputClasses);
            ref1 = SoftmaxRows(ref1, OutputClasses);
        }
        var refLoss = reference.ReadAsDouble("loss0")[0];

        // Diagnostic A/B (AIDOTNET_PARITY_EAGER=1): run the step on the eager tape instead of the fused compiled
        // plan, to tell a fused-plan defect from a backward defect.
        if (Environment.GetEnvironmentVariable("AIDOTNET_PARITY_EAGER") == "1")
        {
            AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(
                new AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions { EnableCompilation = false });
        }
        if (Environment.GetEnvironmentVariable("AIDOTNET_PARITY_LAYERWISE") == "1")
        {
            // Diagnostic: per-layer output checksum of an inference forward, to compare CPU against CUDA.
            Network.SetTrainingMode(false);
            var activation = input;
            foreach (var layer in Network.Layers)
            {
                activation = layer.Forward(activation);
                var values = activation.ToArray();
                double s = 0, sa = 0; foreach (var v in values) { s += v; sa += Math.Abs(v); }
                Console.WriteLine($"[step1] {name} layer {layer.GetType().Name.Split('`')[0]} [{string.Join("x", activation.Shape.ToArray())}] sum={s:E8} sum|.|={sa:E8}");
            }
        }
        var init = Network.GetParameters().Select(v => (double)v).ToArray();
        var ours0 = Network.Predict(input).ToVector().Select(v => (double)v).ToArray();
        Network.Train(input, labels);
        var trainLoss = Convert.ToDouble(Network.GetLastLoss());
        if (Environment.GetEnvironmentVariable("AIDOTNET_PARITY_GRADS") == "1")
        {
            // Diagnostic: the published gradient surface after the step (compare CPU vs CUDA).
            var grads = Network.GetParameterGradients();
            double sumAbs = 0; for (var k = 0; k < grads.Length; k++) sumAbs += Math.Abs(Convert.ToDouble(grads[k]));
            Console.WriteLine($"[step1] {name} grads n={grads.Length} sum|g|={sumAbs:E6} g[0..2]={Convert.ToDouble(grads[0]):E4},{Convert.ToDouble(grads[1]):E4},{Convert.ToDouble(grads[2]):E4}");
            foreach (var segment in AiDotNet.Agentic.Models.Local.ModelParameterMap.Build(Network))
            {
                double s = 0; for (var k = segment.Offset; k < segment.Offset + segment.Length && k < grads.Length; k++) s += Math.Abs(Convert.ToDouble(grads[k]));
                Console.WriteLine($"[step1] {name}   {segment.Name}[{segment.Length}] sum|g|={s:E6}");
            }
            var flatSegments = new List<(Tensor<float>? Tensor, int Length, bool IsBuffer)>();
            foreach (var layer in Network.Layers.OfType<AiDotNet.NeuralNetworks.Layers.LayerBase<float>>()) layer.AppendFlatParameterLayout(flatSegments);
            var at = 0;
            foreach (var (_, length, _) in flatSegments)
            {
                double s = 0; for (var k = at; k < at + length && k < grads.Length; k++) s += Math.Abs(Convert.ToDouble(grads[k]));
                Console.WriteLine($"[step1] {name}     tensor@{at}[{length}] sum|g|={s:E6}");
                at += length;
            }
        }
        // AIDOTNET_PARITY_TRAIN_STEPS=N (diagnostic): keep training on the same batch and print the loss, to tell "the
        // step never applies" from "step 1 is special". The step-1 comparison below is only meaningful at the default 1.
        if (int.TryParse(Environment.GetEnvironmentVariable("AIDOTNET_PARITY_TRAIN_STEPS"), out var extraSteps) && extraSteps > 1)
        {
            for (var s = 2; s <= extraSteps; s++)
            {
                Network.Train(input, labels);
                Console.WriteLine($"[step1] {name} step {s} loss {Convert.ToDouble(Network.GetLastLoss()):F6}");
                if (Environment.GetEnvironmentVariable("AIDOTNET_PARITY_GRADS") == "1")
                {
                    var g = Network.GetParameterGradients();
                    double gs = 0; for (var k = 0; k < g.Length; k++) gs += Math.Abs(Convert.ToDouble(g[k]));
                    Console.WriteLine($"[step1] {name} step {s} sum|g|={gs:E6}");
                }
            }
        }
        var ours1 = Network.Predict(input).ToVector().Select(v => (double)v).ToArray();

        // Localize a step mismatch: load PyTorch's post-step weights through the same importer and compare each
        // layer's parameter update (ours - init vs theirs - init) by direction and relative error.
        var oursAfter = Network.GetParameters().Select(v => (double)v).ToArray();
        // Gradient check: PyTorch's pre-clip gradients, loaded through the same importer so they land in this
        // network's layout, against the gradients this step published. Sees gradient SCALE, which the step-1
        // update cannot (Adam's first step is ~lr*sign(g)).
        var gradReport = new List<string>();
        double gradCos = double.NaN, gradRatio = double.NaN;
        var gradsPath = Path.Combine(referenceDir, $"{name}.grads.safetensors");
        if (File.Exists(gradsPath))
        {
            var oursGrad = Network.GetParameterGradients().Select(v => (double)v).ToArray();
            AiDotNet.Agentic.Models.Local.PyTorchStateDictImporter.Import(Network,
                AiDotNet.Agentic.Models.Local.SafetensorsReader.Read(File.ReadAllBytes(gradsPath)), PyTorchModulePrefixes);
            var theirsGrad = Network.GetParameters().Select(v => (double)v).ToArray();
            Network.SetParameters(new Vector<float>(oursAfter.Select(v => (float)v).ToArray()));
            static (double Cos, double Ratio) Compare(double[] a, double[] b, int from, int count)
            {
                double dot = 0, na = 0, nb = 0;
                for (var k = from; k < from + count; k++) { dot += a[k] * b[k]; na += a[k] * a[k]; nb += b[k] * b[k]; }
                return (dot / Math.Max(Math.Sqrt(na * nb), double.Epsilon), Math.Sqrt(na) / Math.Max(Math.Sqrt(nb), double.Epsilon));
            }
            if (oursGrad.Length == theirsGrad.Length)
            {
                var (cos, ratio) = Compare(oursGrad, theirsGrad, 0, oursGrad.Length);
                gradCos = cos; gradRatio = ratio;
                gradReport.Add($"grad cos={cos:F6} |ours|/|torch|={ratio:F4}");
                var layout = new List<(Tensor<float>? Tensor, int Length, bool IsBuffer)>();
                foreach (var layer in Network.Layers.OfType<AiDotNet.NeuralNetworks.Layers.LayerBase<float>>()) layer.AppendFlatParameterLayout(layout);
                var at = 0;
                foreach (var (_, length, _) in layout)
                {
                    var (c, r) = Compare(oursGrad, theirsGrad, at, length);
                    gradReport.Add($"grad tensor@{at}[{length}] cos={c:F5} ratio={r:F4}");
                    at += length;
                }
            }
            else
            {
                gradReport.Add($"grad length mismatch: ours {oursGrad.Length}, torch {theirsGrad.Length}");
            }
        }
        AiDotNet.Agentic.Models.Local.PyTorchStateDictImporter.Import(Network, AiDotNet.Agentic.Models.Local.SafetensorsReader.Read(
            File.ReadAllBytes(Path.Combine(referenceDir, $"{name}.weights1.safetensors"))), PyTorchModulePrefixes);
        var theirsAfter = Network.GetParameters().Select(v => (double)v).ToArray();
        var layerReport = new List<string>();
        // One row per trainable tensor (weight and bias separately), in flat-vector order.
        var tensorSegments = new List<(string Name, int Offset, int Length)>();
        var walk = 0;
        foreach (var layer in Network.Layers.OfType<AiDotNet.NeuralNetworks.Layers.LayerBase<float>>())
        {
            var j = 0;
            foreach (var tensor in layer.GetTrainableParameters())
            {
                var dims = string.Join("x", Enumerable.Range(0, tensor.Shape.Length).Select(i => tensor.Shape[i]));
                tensorSegments.Add(($"{layer.GetType().Name.Split('`')[0]}.p{j++}[{dims}]", walk, tensor.Length));
                walk += tensor.Length;
            }
        }
        layerReport.Add($"train-path loss {trainLoss:F6}");
        layerReport.AddRange(gradReport);
        foreach (var segment in tensorSegments)
        {
            double d = 0, on = 0, tn = 0, en = 0;
            for (var k = segment.Offset; k < segment.Offset + segment.Length; k++)
            {
                double a = oursAfter[k] - init[k], b = theirsAfter[k] - init[k];
                d += a * b; on += a * a; tn += b * b; en += (a - b) * (a - b);
            }
            var segCos = d / Math.Max(Math.Sqrt(on * tn), double.Epsilon);
            var segErr = Math.Sqrt(en) / Math.Max(Math.Sqrt(tn), double.Epsilon);
            layerReport.Add($"{segment.Name} cos={segCos:F5} relErr={segErr:E2}");
        }

        // Zip stops at the shorter side, and Max throws on an empty one: prove "same shape" before "same function".
        if (ours0.Length == 0 || ours0.Length != ref0.Length || ours1.Length != ref1.Length || ours0.Length != ours1.Length)
        {
            throw new InvalidOperationException(
                $"[step1] {name}: logit shapes differ, ours {ours0.Length} -> {ours1.Length} values, " +
                $"PyTorch {ref0.Length} -> {ref1.Length}; the comparison would cover the wrong elements.");
        }
        var forwardMaxAbs = ours0.Zip(ref0, (a, b) => Math.Abs(a - b)).Max();
        // CrossEntropy log-softmaxes its input; log-softmax of log-probabilities is the identity, so log(p) is exact.
        var ourLoss = CrossEntropy(PredictReturnsProbabilities ? ours0.Select(p => Math.Log(Math.Max(p, 1e-300))).ToArray() : ours0, classes, OutputClasses);
        var ourDelta = ours1.Zip(ours0, (a, b) => a - b).ToArray();
        var refDelta = ref1.Zip(ref0, (a, b) => a - b).ToArray();
        var dot = ourDelta.Zip(refDelta, (a, b) => a * b).Sum();
        var ourNorm = Math.Sqrt(ourDelta.Sum(v => v * v));
        var refNorm = Math.Sqrt(refDelta.Sum(v => v * v));
        var cosine = dot / Math.Max(ourNorm * refNorm, double.Epsilon);
        var relError = Math.Sqrt(ourDelta.Zip(refDelta, (a, b) => (a - b) * (a - b)).Sum()) / Math.Max(refNorm, double.Epsilon);
        // The published gradients are post-clip: expected |ours|/|torch| = min(1, maxNorm / preClipNorm), maxNorm 1.
        var preClipNorm = reference.TensorNames.Contains("grad_norm") ? reference.ReadAsDouble("grad_norm")[0] : double.NaN;
        var expectedRatio = double.IsNaN(preClipNorm) ? double.NaN : Math.Min(1.0, 1.0 / preClipNorm);
        // After extra steps, ours covers N steps against PyTorch's one: the numbers are diagnostics, not a verdict.
        return new Step1Result(name, forwardMaxAbs, ourLoss, refLoss, cosine, relError, layerReport, gradCos, gradRatio, expectedRatio)
        {
            DiagnosticOnly = extraSteps > 1,
        };
    }

    private static double[] SoftmaxRows(double[] logits, int numClasses)
    {
        var result = new double[logits.Length];
        for (var row = 0; row < logits.Length / numClasses; row++)
        {
            var max = double.NegativeInfinity;
            for (var c = 0; c < numClasses; c++) max = Math.Max(max, logits[row * numClasses + c]);
            double sum = 0;
            for (var c = 0; c < numClasses; c++) sum += result[row * numClasses + c] = Math.Exp(logits[row * numClasses + c] - max);
            for (var c = 0; c < numClasses; c++) result[row * numClasses + c] /= sum;
        }
        return result;
    }

    private static double CrossEntropy(double[] logits, double[] classes, int numClasses)
    {
        double total = 0;
        for (var b = 0; b < classes.Length; b++)
        {
            var row = logits.Skip(b * numClasses).Take(numClasses).ToArray();
            var max = row.Max();
            var logSum = max + Math.Log(row.Sum(v => Math.Exp(v - max)));
            total += logSum - row[(int)classes[b]];
        }
        return total / classes.Length;
    }

    public virtual void LoadSyntheticBatch(int batchSize)
    {
        var perSample = InputShapePerSample;
        var sampleSize = perSample.Aggregate(1, (a, b) => a * b);
        var fullShape = new[] { batchSize }.Concat(perSample).ToArray();
        var inputs = new float[batchSize * sampleSize];
        // Standard normal (Box-Muller), the twin's torch.randn. Uniform [0, 1) inputs were a different problem: PyTorch's
        // own MLP on them moves its loss 2.309 -> 2.295 over the 60 timed steps against 2.308 -> 0.699 on randn, so the
        // two sides' loss curves could not be compared.
        for (var i = 0; i < inputs.Length; i++)
        {
            double u1 = 1.0 - Random.NextDouble(), u2 = Random.NextDouble();
            inputs[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
        }
        Input = new Tensor<float>(inputs, fullShape);

        var labels = new float[batchSize * OutputClasses];
        for (var b = 0; b < batchSize; b++)
        {
            var cls = Random.Next(OutputClasses);
            labels[b * OutputClasses + cls] = 1f;
        }
        Label = new Tensor<float>(labels, [batchSize, OutputClasses]);
    }

    public void Forward()
    {
        // Real inference: walks the layer stack, runs activations + ops.
        var _ = Network.Predict(Input);
    }

    public virtual void Backward()
    {
        // PyTorch runs `loss = criterion(model(x), y); loss.backward()` then
        // optimizer.step(). AiDotNet's Train(input, expected) is the equivalent:
        // forward + GradientTape backward + optimizer step in one call (and, with
        // PR #1469's gate, the compiled fused step when the optimizer maps). For
        // the per-batch wall-time measurement Backward does the full train step
        // and Step is a no-op — gradientSeconds therefore captures backward+step.
        Network.Train(Input, Label);
        _hasTrainingLoss = true;
    }

    public void Step()
    {
        // Real optimizer step happened inside Backward()'s Train call.
    }

    // GetLastLoss returns zero before any step, so report no loss until Train has run.
    private bool _hasTrainingLoss;

    public double? LastLoss => _hasTrainingLoss ? Convert.ToDouble(Network.GetLastLoss()) : null;
}

internal sealed class AiDotNetMlpModel : AiDotNetBenchmarkModel
{
    public AiDotNetMlpModel(int seed) : base(seed) { }
    protected override int[] InputShapePerSample => new[] { 784 };
    protected override int OutputClasses => 10;
    protected override IReadOnlyList<string> PyTorchModulePrefixes => ["net.0", "net.2", "net.4"];
    protected override NeuralNetworkBase<float> BuildNetwork()
    {
        // Linear(784,512)+ReLU+Linear(512,128)+ReLU+Linear(128,10).
        var layers = new List<ILayer<float>>
        {
            new DenseLayer<float>(512, (IActivationFunction<float>)new ReLUActivation<float>()),
            new DenseLayer<float>(128, (IActivationFunction<float>)new ReLUActivation<float>()),
            new DenseLayer<float>(10, activationFunction: NoActivation),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 784,
            outputSize: 10,
            layers: layers);
        return new FeedForwardNeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>());
    }
}

/// <summary>
/// Fused-primitive MLP: identical 784→512→128→10 ReLU shape as
/// <see cref="AiDotNetMlpModel"/>, but inference routes explicitly through
/// <c>IEngine.MlpForward</c> — the fused, thread-capped multi-layer kernel.
/// Forward-only (MlpForward throws under a GradientTape), so training is a no-op;
/// training perf for this shape is measured by the plain "mlp" model.
/// </summary>
internal sealed class AiDotNetMlpFusedModel : IBenchmarkModel
{
    private static readonly int[] LayerSizes = [784, 512, 128, 10];
    private readonly Tensor<float>[] _weights;
    private readonly Tensor<float>?[] _biases;
    private Tensor<float> _input = Tensor<float>.Empty();

    // Forward-only model: the label half is unused.
    public (Tensor<float> Input, Tensor<float> Label) CurrentBatch
    {
        get => (_input, Tensor<float>.Empty());
        set => _input = value.Input;
    }

    public AiDotNetMlpFusedModel(int seed)
    {
        var rng = new Random(seed);
        _weights = new Tensor<float>[LayerSizes.Length - 1];
        _biases = new Tensor<float>?[LayerSizes.Length - 1];
        for (var i = 0; i < _weights.Length; i++)
        {
            int inF = LayerSizes[i], outF = LayerSizes[i + 1];
            var scale = (float)Math.Sqrt(2.0 / inF);
            var w = new float[inF * outF];
            for (var k = 0; k < w.Length; k++) w[k] = (float)(rng.NextDouble() - 0.5) * 2f * scale;
            _weights[i] = new Tensor<float>(w, [inF, outF]);
            var b = new float[outF];
            for (var k = 0; k < b.Length; k++) b[k] = (float)(rng.NextDouble() - 0.5) * 0.01f;
            _biases[i] = new Tensor<float>(b, [outF]);
        }
        ParameterCount = _weights.Sum(w => (long)w.Length) + _biases.Sum(b => (long)(b?.Length ?? 0));
    }

    public long ParameterCount { get; }

    public void LoadSyntheticBatch(int batchSize)
    {
        var data = new float[batchSize * 784];
        var rng = new Random(1234);
        // Standard normal, the same inputs as the mlp row and the twin's torch.randn.
        for (var i = 0; i < data.Length; i++)
        {
            double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
            data[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
        }
        _input = new Tensor<float>(data, [batchSize, 784]);
    }

    public void Forward()
    {
        // activation(x @ Wᵢ + bᵢ) for every layer in one fused call.
        var _ = AiDotNet.Tensors.Engines.AiDotNetEngine.Current.MlpForward(
            _input, _weights, _biases,
            AiDotNet.Tensors.Engines.FusedActivationType.ReLU,
            AiDotNet.Tensors.Engines.FusedActivationType.None);
    }

    public void Backward() { }
    public void Step() { }
    public bool IsInferenceOnly => true;
}

internal sealed class AiDotNetCnnModel : AiDotNetBenchmarkModel
{
    public AiDotNetCnnModel(int seed) : base(seed) { }
    protected override int[] InputShapePerSample => new[] { 1, 28, 28 };
    protected override int OutputClasses => 10;
    protected override IReadOnlyList<string> PyTorchModulePrefixes => ["features.0", "features.3", "head"];
    protected override NeuralNetworkBase<float> BuildNetwork()
    {
        // Mirror the PyTorch CNN exactly (benchmark.py): Conv2d(1,16,3,pad=1)+ReLU+MaxPool(2) +
        // Conv2d(16,32,3,pad=1)+ReLU+AdaptiveAvgPool2d((4,4)) + Flatten + Linear(32*4*4=512, 10).
        // (Previously the second stage used MaxPool(2) → 32×7×7=1568-wide head, a different workload
        // and head size than PyTorch's 512-wide head, making the parity numbers non-comparable.)
        var layers = new List<ILayer<float>>
        {
            new ConvolutionalLayer<float>(outputDepth: 16, kernelSize: 3, stride: 1, padding: 1,
                                          activationFunction: new ReLUActivation<float>()),
            new MaxPoolingLayer<float>(poolSize: 2, stride: 2),
            new ConvolutionalLayer<float>(outputDepth: 32, kernelSize: 3, stride: 1, padding: 1,
                                          activationFunction: new ReLUActivation<float>()),
            new AdaptiveAveragePoolingLayer<float>(outputHeight: 4, outputWidth: 4),
            new FlattenLayer<float>(),
            new DenseLayer<float>(10, activationFunction: NoActivation),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 28, inputWidth: 28, inputDepth: 1,
            outputSize: 10,
            layers: layers);
        return new ConvolutionalNeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>());
    }
}

internal sealed partial class AiDotNetLstmModel : AiDotNetBenchmarkModel
{
    public AiDotNetLstmModel(int seed) : base(seed) { }
    protected override int[] InputShapePerSample => new[] { 32, 32 };
    protected override int OutputClasses => 10;
    protected override IReadOnlyList<string> PyTorchModulePrefixes => ["lstm", "head"];
    protected override NeuralNetworkBase<float> BuildNetwork()
    {
        // LSTM(input=32, hidden=64) + last-timestep slice + Linear(64, 10).
        var layers = new List<ILayer<float>>
        {
            new LSTMLayer<float>(hiddenSize: 64),
            new SequenceTokenSliceLayer<float>(SequenceTokenSliceLayer<float>.Position.Last),
            new DenseLayer<float>(10, activationFunction: NoActivation),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            // [sequence 32, features 32]: a OneDimensional/inputSize 32 architecture resolves the LSTM's shape contract
            // from a rank-1 [32] input, declaring [1, 64] where the layer returns [B, 32, 64]; eager training rejects that.
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32,
            inputWidth: 32,
            outputSize: 10,
            layers: layers);
        return new LSTMNeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>(), outputActivation: NoActivation);
    }
}

internal sealed class AiDotNetTransformerModel : AiDotNetBenchmarkModel
{
    public AiDotNetTransformerModel(int seed) : base(seed) { }
    protected override int[] InputShapePerSample => new[] { 32, 32 };
    protected override int OutputClasses => 10;
    protected override bool PredictReturnsProbabilities => true;
    protected override IReadOnlyList<string> PyTorchModulePrefixes => ["proj", "encoder.layers.0", "encoder.layers.1", "head"];
    protected override NeuralNetworkBase<float> BuildNetwork()
    {
        // Linear(32,64) + 2× TransformerEncoderLayer(d_model=64,nhead=4,dim_ff=128)
        // + mean(seq) + Linear(64,10), via AiDotNet's production Transformer<float>.
        var arch = new TransformerArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            numEncoderLayers: 2,
            numDecoderLayers: 0,
            numHeads: 4,
            modelDimension: 64,
            feedForwardDimension: 128,
            inputSize: 32,
            outputSize: 10,
            dropoutRate: 0.0,
            maxSequenceLength: 32,
            vocabularySize: 0,
            usePositionalEncoding: false, // the PyTorch twin has no positional encoding
            sequencePooling: SequencePoolingMode.MeanPool);
        return new Transformer<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>());
    }
}

internal sealed class AiDotNetGruModel : AiDotNetBenchmarkModel
{
    public AiDotNetGruModel(int seed) : base(seed) { }
    // No gru.weights.safetensors reference exists yet, so --verify-step1 must skip this row, not abort on the load.
    public override bool HasStep1Twin => false;
    protected override int[] InputShapePerSample => new[] { 32, 32 };
    protected override int OutputClasses => 10;
    protected override IReadOnlyList<string> PyTorchModulePrefixes => ["gru", "head"];
    protected override NeuralNetworkBase<float> BuildNetwork()
    {
        // GRU(input=32, hidden=64) + last-timestep slice + Linear(64, 10), the LSTM row's shape with a GRU cell.
        var layers = new List<ILayer<float>>
        {
            new GRULayer<float>(hiddenSize: 64, returnSequences: true),
            new SequenceTokenSliceLayer<float>(SequenceTokenSliceLayer<float>.Position.Last),
            new DenseLayer<float>(10, activationFunction: NoActivation),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32,
            inputWidth: 32,
            outputSize: 10,
            layers: layers);
        return new GRUNeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>());
    }
}

internal sealed class AiDotNetDecoderLmModel : AiDotNetBenchmarkModel
{
    internal const int Vocabulary = 512;
    internal const int Positions = 64;
    private const int Width = 128;

    public AiDotNetDecoderLmModel(int seed) : base(seed) { }
    public override bool HasStep1Twin => false;
    protected override int[] InputShapePerSample => new[] { Positions };
    protected override int OutputClasses => Vocabulary;
    protected override IReadOnlyList<string> PyTorchModulePrefixes => [];
    protected override NeuralNetworkBase<float> BuildNetwork()
    {
        var layers = new List<ILayer<float>> { new EmbeddingLayer<float>(Vocabulary, Width) };
        for (int block = 0; block < 2; block++)
            layers.Add(new PreLNTransformerBlock<float>(Width, 4 * Width,
                new MultiHeadAttentionLayer<float>(4, Width / 4) { UseCausalMask = true }));
        layers.Add(new RMSNormalizationLayer<float>(Width));
        layers.Add(new DenseLayer<float>(Vocabulary, activationFunction: NoActivation));
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: Positions,
            outputSize: Vocabulary,
            layers: layers);
        return new NeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>());
    }

    /// <summary>
    /// Token sequences that follow t[i+1] = (7 t[i] + 3) mod V from a random first token, with the next token as the
    /// one-hot target at every position: learnable, so the loss falls on both sides (benchmark.py's lm_batch).
    /// </summary>
    public override void LoadSyntheticBatch(int batchSize)
    {
        var tokens = new float[batchSize * Positions];
        var labels = new float[batchSize * Positions * Vocabulary];
        for (int b = 0; b < batchSize; b++)
        {
            int token = Random.Next(Vocabulary);
            for (int t = 0; t < Positions; t++)
            {
                tokens[b * Positions + t] = token;
                token = (7 * token + 3) % Vocabulary;
                labels[(b * Positions + t) * Vocabulary + token] = 1f;
            }
        }

        Input = new Tensor<float>(tokens, [batchSize, Positions]);
        Label = new Tensor<float>(labels, [batchSize, Positions, Vocabulary]);
    }
}

internal sealed class AiDotNetGcnModel : AiDotNetBenchmarkModel
{
    private const int Nodes = 32;
    private const int Features = 16;

    public AiDotNetGcnModel(int seed) : base(seed) { }
    public override bool HasStep1Twin => false;
    protected override int[] InputShapePerSample => new[] { Nodes, Features };
    protected override int OutputClasses => 10;
    protected override IReadOnlyList<string> PyTorchModulePrefixes => ["gc1", "gc2", "head"];
    protected override NeuralNetworkBase<float> BuildNetwork()
    {
        // Kipf & Welling GCN layers, A_hat (X W) + b with A_hat = D^-1/2 (A + I) D^-1/2, then a graph-level readout.
        var layers = new List<ILayer<float>>
        {
            new GraphConvolutionalLayer<float>(Features, 64, new ReLUActivation<float>()),
            new GraphConvolutionalLayer<float>(64, 64, new ReLUActivation<float>()),
            new MeanLayer<float>(axis: 1),
            new DenseLayer<float>(10, activationFunction: NoActivation),
        };
        var arch = new NeuralNetworkArchitecture<float>(
            // Per node, as GraphNeuralNetwork's own default declares it: the node axis comes from the graph.
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: Features,
            outputSize: 10,
            layers: layers);
        var network = new GraphNeuralNetwork<float>(arch, lossFunction: new CrossEntropyWithLogitsLoss<float>(),
            graphConvolutionalVectorActivation: null);
        network.SetAdjacencyMatrix(KipfGraph());
        return network;
    }

    /// <summary>
    /// Standard-normal node features; the class is whichever of the first ten features has the largest mean over the
    /// nodes, so the label is learnable and the loss falls (benchmark.py's gcn_batch).
    /// </summary>
    public override void LoadSyntheticBatch(int batchSize)
    {
        base.LoadSyntheticBatch(batchSize);
        var x = Input.ToArray();
        var labels = new float[batchSize * 10];
        for (int b = 0; b < batchSize; b++)
        {
            int best = 0;
            double bestMean = double.NegativeInfinity;
            for (int f = 0; f < 10; f++)
            {
                double sum = 0;
                for (int n = 0; n < Nodes; n++) sum += x[(b * Nodes + n) * Features + f];
                if (sum > bestMean) (best, bestMean) = (f, sum);
            }

            labels[b * 10 + best] = 1f;
        }

        Label = new Tensor<float>(labels, [batchSize, 10]);
    }

    /// <summary>
    /// The graph of benchmark.py's kipf_graph: a ring over the nodes plus a chord i -> i+5 from every third node (so
    /// degrees differ and the normalization is not a constant), with self-loops, normalized D^-1/2 (A + I) D^-1/2.
    /// </summary>
    private static Tensor<float> KipfGraph()
    {
        var a = new double[Nodes, Nodes];
        for (int i = 0; i < Nodes; i++)
        {
            a[i, i] = 1;
            a[i, (i + 1) % Nodes] = a[(i + 1) % Nodes, i] = 1;
            if (i % 3 == 0) a[i, (i + 5) % Nodes] = a[(i + 5) % Nodes, i] = 1;
        }

        var degree = new double[Nodes];
        for (int i = 0; i < Nodes; i++)
            for (int j = 0; j < Nodes; j++)
                degree[i] += a[i, j];

        var normalized = new Tensor<float>([Nodes, Nodes]);
        for (int i = 0; i < Nodes; i++)
            for (int j = 0; j < Nodes; j++)
                normalized[i, j] = (float)(a[i, j] / Math.Sqrt(degree[i] * degree[j]));
        return normalized;
    }
}

internal enum VisionFamily { ResNet18, ResNet50, Vgg11, MobileNetV2, DenseNet121, VisionTransformer }

/// <summary>
/// A production vision network built through its own configuration class at CIFAR shape. These rows have no
/// step-1 weight map: they measure the shipped architecture against torchvision's definition of it, not a
/// layer-for-layer twin, so the report carries both parameter counts instead of an equivalence check.
/// </summary>
internal sealed class AiDotNetVisionModel(int seed, VisionFamily family) : AiDotNetBenchmarkModel(seed)
{
    private const int ImageSize = 32;
    private const int Classes = 10;

    // A field initializer runs before the base constructor, which is where BuildNetwork is called.
    private readonly VisionFamily _family = family;

    protected override int[] InputShapePerSample => new[] { 3, ImageSize, ImageSize };
    protected override int OutputClasses => Classes;
    protected override IReadOnlyList<string> PyTorchModulePrefixes => [];
    public override bool HasStep1Twin => false;

    protected override NeuralNetworkBase<float> BuildNetwork()
    {
        var arch = new NeuralNetworkArchitecture<float>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: ImageSize, inputWidth: ImageSize, inputDepth: 3,
            outputSize: Classes);
        var loss = new CrossEntropyWithLogitsLoss<float>();
        return _family switch
        {
            VisionFamily.ResNet18 => new ResNetNetwork<float>(arch, lossFunction: loss,
                options: new ResNetOptions { Variant = ResNetVariant.ResNet18, NumClasses = Classes, InputHeight = ImageSize, InputWidth = ImageSize }),
            VisionFamily.ResNet50 => new ResNetNetwork<float>(arch, lossFunction: loss,
                options: new ResNetOptions { Variant = ResNetVariant.ResNet50, NumClasses = Classes, InputHeight = ImageSize, InputWidth = ImageSize }),
            VisionFamily.Vgg11 => new VGGNetwork<float>(arch, lossFunction: loss,
                options: new VGGOptions { Variant = VGGVariant.VGG11, NumClasses = Classes, InputHeight = ImageSize, InputWidth = ImageSize, DropoutRate = 0.0 }),
            VisionFamily.MobileNetV2 => new MobileNetV2Network<float>(arch, lossFunction: loss,
                options: new MobileNetV2Options { WidthMultiplier = MobileNetV2WidthMultiplier.Alpha100, NumClasses = Classes, InputHeight = ImageSize, InputWidth = ImageSize }),
            VisionFamily.DenseNet121 => new DenseNetNetwork<float>(arch, lossFunction: loss,
                options: new DenseNetOptions { Variant = DenseNetVariant.DenseNet121, NumClasses = Classes, InputHeight = ImageSize, InputWidth = ImageSize }),
            VisionFamily.VisionTransformer => new VisionTransformer<float>(arch, lossFunction: loss,
                options: new VisionTransformerOptions { ImageHeight = ImageSize, ImageWidth = ImageSize, InputChannels = 3, PatchSize = 4, NumClasses = Classes, HiddenDim = 192, NumLayers = 6, NumHeads = 3, MlpDim = 768 }),
            _ => throw new ArgumentOutOfRangeException(nameof(_family), _family, null),
        };
    }
}

/// <summary>
/// The device allocator's peaks over a window that spans peak-counter resets. <see cref="BenchmarkPhaseTelemetry"/>
/// resets the counters at every phase marker; each reset first folds the interval's peaks in here, so a read at the
/// end of a phase returns the largest peak of the whole phase, not only what the last interval left.
/// </summary>
internal static class AllocatorPeakWindow
{
    private static readonly object Gate = new();
    private static readonly Dictionary<string, long> Maxima = new(StringComparer.Ordinal);

    /// <summary>Starts a window: clears the accumulated maxima and the allocator's counters.</summary>
    public static void Begin()
    {
        lock (Gate)
        {
            Maxima.Clear();
            AiDotNet.Tensors.Engines.DevicePrimitives.GpuMemoryStats.ResetPeakStats();
        }
    }

    /// <summary>Folds the interval that just ended into the window, then resets the allocator's counters.</summary>
    public static void FoldAndReset()
    {
        lock (Gate)
        {
            Fold();
            AiDotNet.Tensors.Engines.DevicePrimitives.GpuMemoryStats.ResetPeakStats();
        }
    }

    /// <summary>The window's peak for <paramref name="key"/> (the interval still open included), or null when the allocator does not report it.</summary>
    public static long? Peak(string key)
    {
        lock (Gate)
        {
            Fold();
            return Maxima.TryGetValue(key, out long bytes) ? bytes : null;
        }
    }

    private static void Fold()
    {
        foreach (var pair in AiDotNet.Tensors.Engines.DevicePrimitives.GpuMemoryStats.Stats())
        {
            if (!pair.Key.EndsWith(".peak", StringComparison.Ordinal)) continue;
            if (!Maxima.TryGetValue(pair.Key, out long seen) || pair.Value > seen) Maxima[pair.Key] = pair.Value;
        }
    }
}

internal sealed class ResourceMonitor : IDisposable
{
    private readonly Process _process = Process.GetCurrentProcess();
    private readonly CancellationTokenSource _cts = new();
    private readonly List<double> _rssMb = [];
    private readonly List<double> _gpuMemMb = [];
    private readonly Task _task;
    private readonly Task? _gpuTask;
    private readonly bool _trackAllocator;

    private ResourceMonitor()
    {
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        // The allocator peaks cover this phase only, as benchmark.py resets torch's at the phase's start. They are this
        // process's own counters, which no external sampler can supply, so they are tracked before the external-monitor
        // return below: only the background sampling is the external runner's.
        _trackAllocator = engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine;
        if (_trackAllocator) AllocatorPeakWindow.Begin();
        // The gate runner uses the same external sampler for both frameworks.
        if (Environment.GetEnvironmentVariable("AIDOTNET_BENCH_EXTERNAL_MONITOR") == "1")
        {
            _task = Task.CompletedTask;
            return;
        }
        _task = Task.Run(async () =>
        {
            while (!_cts.IsCancellationRequested)
            {
                _process.Refresh();
                _rssMb.Add(_process.WorkingSet64 / 1024d / 1024d);
                await Task.Delay(100, _cts.Token).ContinueWith(_ => { });
            }
        });
        // GPU runs only (#2561's "peak VRAM must not exceed PyTorch's"): nvidia-smi's memory.used, exactly what
        // benchmark.py's ResourceMonitor samples for torch on a CUDA device. It is device-wide, as on the torch side.
        // The sample is pinned to the engine's GPU (nvidia-smi --id); when that GPU cannot be identified, VRAM is
        // not reported rather than read from whichever GPU nvidia-smi lists first.
        string? gpuId = engine is AiDotNet.Tensors.Engines.DirectGpuTensorEngine ? NvidiaSmi.ResolveDevice(engine.Name) : null;
        if (gpuId is not null)
            _gpuTask = Task.Run(async () =>
            {
                while (!_cts.IsCancellationRequested)
                {
                    var line = NvidiaSmi.TryRead(gpuId);
                    var parts = line?.Split(',');
                    if (parts is { Length: >= 2 } && double.TryParse(parts[1].Trim(),
                            System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double mem))
                        lock (_gpuMemMb) _gpuMemMb.Add(mem);
                    await Task.Delay(100, _cts.Token).ContinueWith(_ => { });
                }
            });
    }

    public static ResourceMonitor Start() => new();

    // ProcessRssMbPeak is the max sampled WorkingSet64 — the WHOLE-PROCESS resident
    // set (managed heap + native allocs + runtime), the SAME quantity PyTorch reports
    // via psutil rss_mb_peak. (The field was historically misnamed "ManagedRssMbPeak"
    // though it has always sampled WorkingSet64, not the managed heap — issue #1566.)
    // ProcessRssMbHwm is the OS high-water-mark (PeakWorkingSet64): the true peak the
    // 100 ms sampler can miss between ticks.
    //
    // NvidiaSmiSample stays null. GpuMemMbPeak is sampled on GPU runs only (the constructor gates it on the engine),
    // as benchmark.py gates its nvidia-smi sampling on a CUDA device: nvidia-smi reports device-wide memory, so a CPU
    // run would attribute whatever the desktop GPU was doing (browser, compositor) to itself.
    public ResourceReport Summary()
    {
        _process.Refresh();
        return new ResourceReport(
            ProcessRssMbPeak: Math.Round(_rssMb.Count == 0 ? 0 : _rssMb.Max(), 3),
            ProcessRssMbHwm: Math.Round(_process.PeakWorkingSet64 / 1024d / 1024d, 3),
            NvidiaSmiSample: null,
            GpuMemMbPeak: GpuPeak(),
            GpuAllocatedMbPeak: AllocatorPeak("allocated_bytes.all.peak"),
            GpuReservedMbPeak: AllocatorPeak("reserved_bytes.all.peak"));
    }

    // This process's device allocator peaks over the phase (GpuMemoryStats, PyTorch's allocator semantics): what
    // benchmark.py reads from torch.cuda.max_memory_allocated / max_memory_reserved. Unlike GpuMemMbPeak they exclude
    // the CUDA context and every other process on the device.
    // The maximum over the whole phase: the phase markers reset the allocator's peak counters at every epoch boundary,
    // so the maxima are accumulated across those resets (AllocatorPeakWindow) rather than read from the counters.
    private double? AllocatorPeak(string key)
        => _trackAllocator && AllocatorPeakWindow.Peak(key) is { } bytes
            ? Math.Round(bytes / 1024d / 1024d, 3)
            : null;

    private double? GpuPeak()
    {
        lock (_gpuMemMb) return _gpuMemMb.Count == 0 ? null : _gpuMemMb.Max();
    }

    public void Dispose()
    {
        _cts.Cancel();
        _task.Wait(TimeSpan.FromSeconds(2));
        _gpuTask?.Wait(TimeSpan.FromSeconds(2));
        _cts.Dispose();
    }
}

internal static class NvidiaSmi
{
    /// <summary>utilization.gpu and memory.used of the GPU <paramref name="id"/> (an nvidia-smi index or UUID).</summary>
    public static string? TryRead(string? id = null)
    {
        var arguments = new List<string> { "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits" };
        if (id is not null) arguments.Add($"--id={id}");
        return Query(arguments)?.FirstOrDefault();
    }

    /// <summary>
    /// The nvidia-smi id of the GPU the engine runs on, or null when it cannot be told apart. A UUID in
    /// CUDA_VISIBLE_DEVICES names it outright; otherwise the single GPU, or the single GPU whose name appears in
    /// the engine description. Tensors exposes no device UUID or PCI bus id, so two GPUs of the same model are
    /// ambiguous unless CUDA_VISIBLE_DEVICES pins one.
    /// </summary>
    public static string? ResolveDevice(string engineDescription)
    {
        var visible = Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES")?.Split(',')[0].Trim();
        if (visible is not null && visible.StartsWith("GPU-", StringComparison.OrdinalIgnoreCase))
            return visible;

        var rows = Query(new List<string> { "--query-gpu=index,name", "--format=csv,noheader" });
        if (rows is null) return null;
        var gpus = rows.Select(row => row.Split(',', 2)).Where(parts => parts.Length == 2)
            .Select(parts => (Index: parts[0].Trim(), Name: parts[1].Trim())).ToList();
        if (gpus.Count == 1) return gpus[0].Index;

        var named = gpus.Where(gpu => engineDescription.Contains(gpu.Name, StringComparison.OrdinalIgnoreCase)).ToList();
        return named.Count == 1 ? named[0].Index : null;
    }

    /// <summary>A timed-out nvidia-smi could not be confirmed terminated; no further child is started.</summary>
    private static volatile bool _childLeftRunning;

    private static List<string>? Query(List<string> arguments)
    {
        if (_childLeftRunning) return null;
        try
        {
            var start = new ProcessStartInfo { FileName = "nvidia-smi", RedirectStandardOutput = true, RedirectStandardError = true };
            foreach (var argument in arguments) start.ArgumentList.Add(argument);
            using var process = Process.Start(start);
            if (process is null) return null;
            if (!process.WaitForExit(1000))
            {
                // Disposing the handle leaves the child running, and the sampler asks again every 100 ms: end it, and
                // start no further queries unless it is confirmed gone (a failed Kill throws and leaves the flag set).
                _childLeftRunning = true;
                process.Kill(entireProcessTree: true);
                _childLeftRunning = !process.WaitForExit(1000);
                return null;
            }
            if (process.ExitCode != 0) return null;
            var lines = new List<string>();
            for (string? line = process.StandardOutput.ReadLine(); line is not null; line = process.StandardOutput.ReadLine())
                if (line.Trim().Length > 0) lines.Add(line);
            return lines;
        }
        catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or InvalidOperationException)
        {
            // nvidia-smi is absent or failed to start: no sample, as before.
            return null;
        }
    }
}

internal static class AiDotNetProbe
{
    public static object Describe()
    {
        // Report the loaded AiDotNet assembly metadata so the report identifies
        // which build ran (working-tree source vs a package). Only the file
        // NAME is recorded: the full Assembly.Location is an absolute local
        // path (user name, machine layout) that leaks environment details
        // into committed benchmark artifacts and breaks reproducibility
        // diffs between machines (review #1488).
        var assembly = typeof(NeuralNetworkBase<float>).Assembly;
        var location = string.Empty;
        try { location = Path.GetFileName(assembly.Location); } catch { /* single-file: no location */ }
        return new
        {
            loaded = true,
            name = assembly.GetName().Name,
            version = assembly.GetName().Version?.ToString(),
            location,
        };
    }
}

/// <summary>
/// Device barrier + the shared statistics both harnesses report. The PyTorch twin calls
/// torch.cuda.synchronize after every timed inference forward and at every epoch end; without
/// the same barrier here, an asynchronous GPU engine would time only kernel ENQUEUE and read
/// impossibly fast. Quantile() uses linear interpolation between order statistics — numpy's
/// default and the same function the Python twin implements — so median/IQR are like-for-like.
/// </summary>
internal static class BenchStats
{
    public static string DeviceName =>
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine ? "cuda" : "cpu";

    public static void SynchronizeDevice()
    {
        if (AiDotNet.Tensors.Engines.AiDotNetEngine.Current is AiDotNet.Tensors.Engines.DirectGpuTensorEngine gpu)
            gpu.SynchronizeStream();
    }

    public static bool ProfileRangeRequested => Environment.GetEnvironmentVariable("PROFILE_RANGE") == "1";

    public static int ProfileInferenceBatch =>
        int.TryParse(Environment.GetEnvironmentVariable("PROFILE_INFERENCE_BATCH"), out var b) ? b : -1;

    // CUDA profiler capture range; a no-op on the CPU engine. The driver library is resolved by platform at run
    // time (nvcuda.dll on Windows, libcuda.so.1 on Linux, where nsys runs), and a missing library or export is a
    // warning that leaves the run unprofiled instead of a DllNotFoundException in the last epoch.
    public static void ProfilerStart() => InvokeProfiler("cuProfilerStart");
    public static void ProfilerStop() => InvokeProfiler("cuProfilerStop");

    private delegate int CuProfilerCall();

    private static void InvokeProfiler(string export)
    {
        if (DeviceName != "cuda") return;
        string library = OperatingSystem.IsWindows() ? "nvcuda.dll" : "libcuda.so.1";
        if (!System.Runtime.InteropServices.NativeLibrary.TryLoad(library, out var handle)
            || !System.Runtime.InteropServices.NativeLibrary.TryGetExport(handle, export, out var address))
        {
            Console.Error.WriteLine($"[bench] PROFILE_RANGE: {export} not found in {library}; this range is not profiled.");
            return;
        }
        var call = System.Runtime.InteropServices.Marshal.GetDelegateForFunctionPointer<CuProfilerCall>(address);
        int status = call();
        if (status != 0)
            Console.Error.WriteLine($"[bench] PROFILE_RANGE: {export} returned CUDA status {status}.");
    }

    public static double Quantile(IReadOnlyList<double> sorted, double q)
    {
        if (sorted.Count == 0) return 0;
        var pos = q * (sorted.Count - 1);
        var lo = (int)Math.Floor(pos);
        var hi = Math.Min(lo + 1, sorted.Count - 1);
        return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
    }
}

internal static class RunEnvironmentProbe
{
    // ThreadCount is a SNAPSHOT taken at probe time, not a stable environment
    // characteristic — the .NET process can spin worker threads up/down across
    // captures. ProcessorCount is the stable concurrency metric; ThreadCount is
    // here only so report readers can see how parallel the runtime actually was
    // at that moment.
    //
    // GcConcurrent is hard-coded false to match the explicit
    // <ConcurrentGarbageCollection>false</ConcurrentGarbageCollection> in
    // AiDotNet.PyTorchParity.csproj. .NET exposes no public runtime API to
    // query this directly; GCSettings.LatencyMode is a different axis
    // (latency-target, not concurrent/non-concurrent) so the prior
    // LatencyMode != Batch check did not actually reflect the configured value.
    public static RunEnvironment Capture() => new(
        Os: System.Runtime.InteropServices.RuntimeInformation.OSDescription,
        Cpu: System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture.ToString(),
        ProcessorCount: System.Environment.ProcessorCount,
        ThreadCount: Process.GetCurrentProcess().Threads.Count,
        GcServer: System.Runtime.GCSettings.IsServerGC,
        GcConcurrent: false,
        EngineDevice: AiDotNet.Tensors.Engines.AiDotNetEngine.Current.GetType().Name,
        // The engine type alone does not identify the DirectGpu backend (CUDA, OpenCL, HIP ...); the name does.
        EngineName: AiDotNet.Tensors.Engines.AiDotNetEngine.Current.Name,
        // The thread count the CPU kernels actually fan out to (AIDOTNET_CPU_THREADS, else the physical core count),
        // recorded so a "matched threads" comparison can be checked against the report.
        CpuThreads: AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism);
}

internal sealed record BenchmarkReport(string Framework, string DotNetRuntime, RunEnvironment Environment, object AiDotNet, List<ModelReport> Results, BenchmarkOptions Protocol);
internal sealed record ModelReport(string Model, string Backend, string Device, long Parameters, TrainingReport? Training, List<InferenceReport> Inference,
    ScaleReport? Scale = null);
// SteadyStateEpochSecondsAvg excludes the first epoch (issue #1566 item 4): the
// AiDotNet first epoch is dominated by JIT + autotune warmup (~2.1 s) and drops to
// ~0.36 s thereafter, so TotalSeconds/EpochSeconds[0] are warmup-skewed; the
// steady-state average is the apples-to-apples training number vs PyTorch.
internal sealed record TrainingReport(double[] EpochSeconds, double TotalSeconds, double SteadyStateEpochSecondsAvg,
    double SteadyStateEpochSecondsMedian, double SteadyStateEpochSecondsP25, double SteadyStateEpochSecondsP75, int StepsPerEpoch, double GradientSecondsAvg, double DataLoadingSecondsAvg, ResourceReport Resources,
    [property: System.Text.Json.Serialization.JsonNumberHandling(System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals)] double? FirstLoss,
    [property: System.Text.Json.Serialization.JsonNumberHandling(System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals)] double? LastLoss);
internal sealed record ResourceReport(double ProcessRssMbPeak, double ProcessRssMbHwm, string? NvidiaSmiSample,
    double? GpuMemMbPeak = null, double? GpuAllocatedMbPeak = null, double? GpuReservedMbPeak = null);
internal sealed record InferenceReport(int BatchSize, double WarmupSecondsAvg, double SteadyStateLatencyMsAvg, double SteadyStateLatencyMsP95,
    double SteadyStateLatencyMsMedian, double SteadyStateLatencyMsP25, double SteadyStateLatencyMsP75, double ThroughputSamplesPerSecond, double MemoryMbPeak);

// Device / thread / GC metadata so a run is verifiably same-hardware as the
// PyTorch baseline (issue #1566 item 3 — "record device/thread-count fields
// (currently absent on the AiDotNet side)"). GcServer/GcConcurrent surface the
// GC mode that drives process RSS, so a memory comparison is interpretable.
internal sealed record RunEnvironment(
    string Os,
    string Cpu,
    int ProcessorCount,
    int ThreadCount,
    bool GcServer,
    bool GcConcurrent,
    string EngineDevice,
    string EngineName,
    int CpuThreads);

internal static class JsonOptions
{
    public static readonly JsonSerializerOptions Default = new() { WriteIndented = true };
}

/// <summary>
/// Outcome of the step-1 equivalence check. Thresholds: the fp32 forward must agree to 1e-4 absolute on the logits
/// (both sides are fp32 with different reduction orders); the post-step logit change must point the same way
/// (cosine >= 0.999) with at most 1% relative error.
/// </summary>
internal sealed record Step1Result(string Model, double ForwardMaxAbs, double OurLoss, double ReferenceLoss,
    double StepDeltaCosine, double StepDeltaRelError, IReadOnlyList<string> LayerUpdates,
    double GradCosine = double.NaN, double GradRatio = double.NaN, double ExpectedGradRatio = double.NaN)
{
    /// <summary>True when ours ran more than the one step the reference covers; such a result has no verdict.</summary>
    public bool DiagnosticOnly { get; init; }

    public bool Pass => !DiagnosticOnly && ForwardAgrees && StepAgrees && GradientAgrees;

    private bool ForwardAgrees => ForwardMaxAbs <= 1e-4;

    private bool StepAgrees => StepDeltaCosine >= 0.999 && StepDeltaRelError <= 0.01;

    // The gradient check is what sees SCALE: Adam's first step (~lr*sign(g)) hides a uniformly scaled gradient.
    // No reference gradients (NaN cosine) means nothing to check.
    private bool GradientAgrees => double.IsNaN(GradCosine) || (GradCosine >= 0.9999 && GradientScaleAgrees);

    private bool GradientScaleAgrees => double.IsNaN(ExpectedGradRatio)
        || Math.Abs(GradRatio - ExpectedGradRatio) <= 1e-3 * Math.Max(1.0, ExpectedGradRatio);

    private string Verdict => DiagnosticOnly ? "DIAGNOSTIC (multi-step, no verdict)" : Pass ? "PASS" : "FAIL";

    public override string ToString() =>
        $"{Model}: {Verdict}  forward max|dlogit|={ForwardMaxAbs:E2}  loss {OurLoss:F6} vs {ReferenceLoss:F6}  " +
        $"step delta cos={StepDeltaCosine:F6} relErr={StepDeltaRelError:E2}  grad cos={GradCosine:F6} ratio={GradRatio:F4} (expect {ExpectedGradRatio:F4})" +
        string.Concat(LayerUpdates.Select(l => $"{Environment.NewLine}         update {l}"));
}
