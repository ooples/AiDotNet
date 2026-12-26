// Compares the finance forecasters of two library versions. Build it once per version (see forecaster-files.csproj):
//   save    <settings.tsv> <folder>  <parallel> [Class,Class]   trains each network three steps, writes it and its answers
//   load    <settings.tsv> <folder>  <parallel> [Class,Class]   opens those files, compares the answers and trains on
//   recipes <settings.tsv> <out.tsv> [Class,Class]              the default optimizer each model really builds
//   steps   <settings.tsv> <out.tsv> <parallel> [Class,Class]   trains batch by batch by hand, with no run length given
//   save-others <folder> [Class,Class]                          the same for trading agents, risk networks and two models
//   load-others <folder> [Class,Class]                          without settings: their types are listed in Others.cs
//   save-regressors <folder> [Class,Class]                      the same for the regression models of Regressors.cs, which
//   load-regressors <folder> [Class,Class]                      also compares the options, a copy and training on
// save and load go through the library's normal licence check.
using System.Collections;
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using AiDotNet;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;

CultureInfo.DefaultThreadCurrentCulture = CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args[0] is "save-regressors" or "load-regressors") return Regressors.Run(args[0] == "save-regressors", args[1], args.Length > 2 ? args[2].Split(',') : null);
if (args[0] is "save-others" or "load-others") return Others.Run(args[0] == "save-others", args[1], args.Length > 2 ? args[2].Split(',') : null);
return args[0] is "recipes" or "steps" or "save" or "load" ? await Compare() : Single();

ForecastingModelBase<double> Create(string name, int seed, string[] settings, ref string notes)
{
    var open = typeof(ForecastingModelBase<>).Assembly.GetTypes().Single(t => t.Name == name + "`1" && t.Namespace!.StartsWith("AiDotNet.Finance.Forecasting"));
    var type = open.MakeGenericType(typeof(double));
    var constructor = type.GetConstructors().Where(c =>
        {
            var p = c.GetParameters();
            return p.Length > 1 && p[0].ParameterType == typeof(NeuralNetworkArchitecture<double>) && p[1].ParameterType != typeof(string)
                && p.Any(q => q.ParameterType.Name.Contains("Options"));
        }).OrderByDescending(c => c.GetParameters().Length).First();
    var optionsType = constructor.GetParameters().First(p => p.ParameterType.Name.Contains("Options")).ParameterType;
    object options = Activator.CreateInstance(optionsType)!;
    ILossFunction<double>? loss = null;
    string[][] same =
    {
        new[] { "ForecastHorizon", "PredictionHorizon" }, new[] { "ModelDimension", "HiddenDimension", "HiddenSize" },
        new[] { "DropoutRate", "Dropout" }, new[] { "LookbackWindow", "ContextLength", "SequenceLength", "ContextWindow" },
    };
    PropertyInfo? Property(string key) => same.Where(s => s.Contains(key)).SelectMany(s => s).Prepend(key)
        .Select(k => optionsType.GetProperty(k)).FirstOrDefault(p => p is { CanWrite: true });
    Property("Seed")?.SetValue(options, seed);
    foreach (string setting in settings)
    {
        var (key, text) = (setting.Split('=')[0], setting.Split('=')[1]);
        if (key == "loss") { loss = text == "mae" ? new MeanAbsoluteErrorLoss<double>() : new MeanSquaredErrorLoss<double>(); continue; }
        if (key == "Seed") continue;
        if (Property(key) is not { } property) { notes += $"no option {key}; "; continue; }
        if (property.Name != key) notes += $"{key} is {property.Name}; ";
        var target = Nullable.GetUnderlyingType(property.PropertyType) ?? property.PropertyType;
        property.SetValue(options, target.IsEnum ? Enum.Parse(target, text) : Convert.ChangeType(text, target));
    }

    int Number(string key) => Property(key)?.GetValue(options) is int n && n > 0 ? n : 1;
    int horizon = Number("ForecastHorizon"), features = Number("NumFeatures"), inputs = Number("LookbackWindow") * features;
    int quantiles = Property("Quantiles")?.GetValue(options) is Array q ? q.Length : Number("NumQuantiles");
    // One feature first, as the site builds them; a model that states other sizes gets its own.
    var sizes = new[] { (1, horizon), (inputs, horizon), (inputs, horizon * features), (1, horizon * quantiles), (inputs, horizon * quantiles) };
    for (int attempt = 0; ; attempt++)
    {
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.TimeSeriesForecasting,
            inputSize: sizes[attempt].Item1, outputSize: sizes[attempt].Item2);
        ForecastingModelBase<double> Build() => (ForecastingModelBase<double>)constructor.Invoke(constructor.GetParameters().Select(p =>
            p.ParameterType == typeof(NeuralNetworkArchitecture<double>) ? architecture
            : p.ParameterType == optionsType ? options
            : loss is not null && p.ParameterType == typeof(ILossFunction<double>) ? loss
            : p.HasDefaultValue ? p.DefaultValue : null).ToArray());
        try
        {
            // The sizes are checked at the first use, which a second model of its own does not notice.
            var trial = Build();
            int answer = trial.Forecast(new Tensor<double>(new[] { 1, trial.SequenceLength, trial.NumFeatures })).Length;
            if (features > 1 && answer != horizon * features && answer != horizon * features * quantiles)
                throw new ArgumentException($"{answer} values for {horizon} steps of {features} features.");
            return Build();
        }
        catch (Exception problem) when ((problem is TargetInvocationException { InnerException: ArgumentException } or ArgumentException)
            && attempt + 1 < sizes.Length) { }
    }
}

// probe step1|recipe1|save1|load1 <Class> <variant> <folder or -> <seed> [Option=Value ...]
int Single()
{
    string mode = args[0], name = args[1], variant = args[2], folder = args[3], notes = "";
    string answer;
    try
    {
        var network = Create(name, int.Parse(args[4]), args.Skip(5).ToArray(), ref notes);
        answer = mode switch { "recipe1" => Recipe(network), "step1" => Steps(network), "save1" => Save(network), _ => Load(network) };
    }
    catch (Exception problem)
    {
        var inner = problem is TargetInvocationException { InnerException: { } i } ? i : problem;
        answer = "ERROR\t" + inner.GetType().Name + ": " + inner.Message.Replace('\n', ' ').Replace('\r', ' ');
    }
    Console.WriteLine($"RESULT\t{name}\t{variant}\t{answer}\t{notes}");
    return 0;

    string Recipe(ForecastingModelBase<double> network)
    {
        var setup = typeof(ForecastingModelBase<>).Assembly.GetTypes().First(t => t.Name == "IOwnTrainingSetup`1").MakeGenericType(typeof(double));
        object optimizer = setup.GetMethod("ResolveTrainingOptimizer")!.Invoke(network, null)!;
        object options = optimizer.GetType().GetMethod("GetOptions", Type.EmptyTypes)!.Invoke(optimizer, null)!;
        object? Of(object from, string property) => from.GetType().GetProperties().FirstOrDefault(p => p.Name == property)?.GetValue(from);
        object? schedule = Of(optimizer, "LearningRateScheduler");
        string[] rates = Array.Empty<string>();
        if (schedule is not null)
            rates = Enumerable.Range(0, 12).Select(_ =>
            {
                object? rate = Of(schedule, "CurrentLearningRate");
                schedule.GetType().GetMethod("Step", Type.EmptyTypes)!.Invoke(schedule, null);
                return Convert.ToDouble(rate).ToString("G4");
            }).ToArray();
        string[] shown = { "InitialLearningRate", "BatchSize", "MaxIterations", "Beta1", "Beta2", "Epsilon", "WeightDecay", "EnableGradientClipping",
            "GradientClippingMethod", "MaxGradientNorm", "MaxGradientValue", "SchedulerStepMode", "UseAMSGrad" };
        return optimizer.GetType().Name.Split('`')[0] + "\t" + (schedule?.GetType().Name ?? "no schedule") + " " + string.Join(",", rates) + "\t"
            + string.Join("; ", shown.Select(n => $"{n}={Of(options, n)}"));
    }

    static (Tensor<double> X, Tensor<double> Y, double[] Series) Batch(ForecastingModelBase<double> network, double[] z, int[] starts)
    {
        int l = network.SequenceLength, h = network.PredictionHorizon, features = network.NumFeatures;
        // Every feature is the same wave at its own size, the first unchanged.
        double[] Rows(int from, int count) => starts.SelectMany(s => z.Skip(s + from).Take(count))
            .SelectMany(v => Enumerable.Range(0, features).Select(f => v * (1 + 0.1 * f))).ToArray();
        return (new Tensor<double>(new[] { starts.Length, l, features }, new Vector<double>(Rows(0, l))),
            new Tensor<double>(new[] { starts.Length, h, features }, new Vector<double>(Rows(l, h))), z);
    }

    static double[] Wave(int length)
    {
        var random = new Random(5);
        double[] v = Enumerable.Range(0, length).Select(t => 10 * Math.Sin(2 * Math.PI * t / 12) + 3 * Math.Cos(2 * Math.PI * t / 6) + 2 * (random.NextDouble() - 0.5)).ToArray();
        double mean = v.Average(), deviation = Math.Sqrt(v.Average(a => (a - mean) * (a - mean)));
        return v.Select(a => (a - mean) / deviation).ToArray();
    }

    static double Error(ForecastingModelBase<double> network, double[] z, int from, int count)
    {
        int h = network.PredictionHorizon;
        double sum = 0;
        for (int i = 0; i < count; i++)
        {
            var (x, y, _) = Batch(network, z, new[] { from + i });
            double[] f = network.Forecast(x).ToArray(), actual = y.ToArray();
            // A network that forecasts quantiles gives several values per step, the median in the middle.
            int levels = f.Length / actual.Length;
            sum += actual.Select((a, t) => Math.Abs(a - f[(t * levels) + (levels / 2)])).Average();
        }
        return sum / count;
    }

    static string Steps(ForecastingModelBase<double> network)
    {
        const int Total = 600, Held = 24;
        int rows = 32;
        int span = network.SequenceLength + network.PredictionHorizon, windows = 400;
        double[] z = Wave(windows + span + span + Held);
        int test = windows + network.SequenceLength; // the held-out targets begin after every training target
        double before = Error(network, z, test, Held);
        var random = new Random(1);
        var clock = Stopwatch.StartNew();
        int done = 0;
        for (; done < Total && clock.Elapsed.TotalMinutes < 10; done++)
        {
            var (x, y, _) = Batch(network, z, Enumerable.Range(0, rows).Select(_ => random.Next(windows)).ToArray());
            try { network.Train(x, y); }
            // The MQCNN of earlier releases reads one window at a time.
            catch (InvalidOperationException) when (done == 0 && rows > 1 && network.GetType().Name.StartsWith("MQCNN")) { rows = 1; }
        }
        double after = Error(network, z, test, Held);
        double naive = Enumerable.Range(test + network.SequenceLength, Held).Average(t => Math.Abs(z[t] - z[t - 1]));
        return string.Join('\t', after < 0.7 * before || after < 0.15 ? "learns" : "DOES NOT LEARN", $"steps {done} of {rows}", "error before " + before.ToString("F4"),
            "after " + after.ToString("F4"), "last value " + naive.ToString("F4"), clock.Elapsed.TotalSeconds.ToString("F0") + " s");
    }

    string PathOf(string end) => Path.Combine(folder, $"{name}.{variant.Replace('/', '-')}.{end}");

    // The MQCNN of earlier releases reads one window at a time.
    Tensor<double> Probe(ForecastingModelBase<double> network) => Batch(network, Wave(200 + network.SequenceLength + network.PredictionHorizon), name == "MQCNN" ? new[] { 0 } : new[] { 0, 50 }).X;

    string Save(ForecastingModelBase<double> network)
    {
        double[] z = Wave(200 + network.SequenceLength + network.PredictionHorizon);
        for (int step = 0; step < 3; step++)
        {
            var (x, y, _) = Batch(network, z, Enumerable.Range(step * 8, name == "MQCNN" ? 1 : 8).ToArray());
            network.Train(x, y);
        }
        Directory.CreateDirectory(folder);
        File.WriteAllBytes(PathOf("bin"), network.Serialize());
        File.WriteAllLines(PathOf("answers"), network.Forecast(Probe(network)).ToArray().Select(v => v.ToString("R")));
        return "saved\t" + network.GetParameters().Length + " parameters";
    }

    string Load(ForecastingModelBase<double> network)
    {
        if (!File.Exists(PathOf("bin"))) return "no file";
        try { network.Deserialize(File.ReadAllBytes(PathOf("bin"))); }
        catch (Exception refusal) { return "refused\t" + refusal.GetType().Name + ": " + refusal.Message.Replace('\n', ' ').Replace('\r', ' '); }
        double[] old = File.ReadAllLines(PathOf("answers")).Select(double.Parse).ToArray(), now = network.Forecast(Probe(network)).ToArray();
        if (old.Length != now.Length) return $"DIFFERENT\t{old.Length} values then, {now.Length} now";
        double gap = old.Zip(now, (p, q) => Math.Abs(p - q)).Max();
        if (!(gap <= 1e-9)) return "DIFFERENT\tlargest gap " + gap.ToString("G4");
        var (tx, ty, _) = Batch(network, Wave(200 + network.SequenceLength + network.PredictionHorizon), Enumerable.Range(0, name == "MQCNN" ? 1 : 8).ToArray());
        network.Train(tx, ty);
        return "same answers\tlargest gap " + gap.ToString("G4") + ", trains on";
    }
}

async Task<int> Compare()
{
    string mode = args[0];
    int parallel = mode == "recipes" ? 4 : int.Parse(args[3]);
    int at = mode == "recipes" ? 3 : 4;
    string[]? wanted = args.Length > at ? args[at].Split(',') : null;
    string output = mode is "save" or "load" ? Path.Combine(args[2], mode + ".tsv") : args[2];
    if (mode is "save" or "load") Directory.CreateDirectory(args[2]);
    File.WriteAllText(output, "model\tsettings\tresult\n");
    using var gate = new SemaphoreSlim(parallel);
    object write = new();
    var runs = new List<string[]>();
    foreach (string line in File.ReadAllLines(args[1]).Skip(1))
    {
        string[] cell = line.Split('\t');
        string type = cell[0];
        if (wanted?.Contains(type) == false) continue;
        string[] given = cell.Length < 2 ? Array.Empty<string>() : cell[1].Split("; ").Where(x => x.Contains('=')).ToArray();
        string single = mode == "recipes" ? "recipe1" : mode == "steps" ? "step1" : mode + "1", folder = mode is "save" or "load" ? args[2] : "-";
        runs.Add(new[] { single, type, "default", folder, "401" });
        if (given.Length > 0) runs.Add(new[] { single, type, "small", folder, "401" }.Concat(given).ToArray());
    }
    await Task.WhenAll(runs.Select(async run =>
    {
        await gate.WaitAsync();
        try
        {
            var info = new ProcessStartInfo(Environment.ProcessPath!) { RedirectStandardOutput = true, RedirectStandardError = true, UseShellExecute = false, CreateNoWindow = true };
            foreach (string a in run) info.ArgumentList.Add(a);
            info.Environment["OMP_NUM_THREADS"] = info.Environment["DOTNET_PROCESSOR_COUNT"] = Math.Max(1, Environment.ProcessorCount / parallel).ToString();
            using var child = Process.Start(info)!;
            var error = child.StandardError.ReadToEndAsync();
            var text = child.StandardOutput.ReadToEndAsync();
            var limit = Task.Delay(TimeSpan.FromMinutes(20));
            if (await Task.WhenAny(child.WaitForExitAsync(), limit) == limit) child.Kill(true);
            string problem = (await error).Replace('\n', ' ').Replace('\r', ' ');
            string line = (await text).Split('\n').LastOrDefault(l => l.StartsWith("RESULT"))?.Trim()
                ?? $"RESULT\t{run[1]}\t{run[2]}\tCRASH OR OVER 20 MINUTES\t{problem[..Math.Min(400, problem.Length)]}";
            lock (write) { File.AppendAllText(output, line["RESULT\t".Length..] + "\n"); Console.WriteLine(line); }
        }
        finally { gate.Release(); }
    }));
    return 0;
}
