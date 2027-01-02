using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Compares the defaults a model really trains with to their recorded source.
/// </summary>
/// <remarks>
/// <para>
/// Read at run time, not from the source code: the optimizer is the object the network steps with, and the options are
/// what their constructor ships. A default passes when <c>[PaperOptimizer]</c> or <c>[PaperDefault]</c> declares the
/// same value, or when TrainingDefaults.tsv records it with a source. Anything else is a gap.
/// </para>
/// <para>
/// A model's optimizer is named with its learning rate and with every setting that is not the optimizer's own default.
/// Those defaults are the same for all models, so <see cref="OptimizerDefaultsTests"/> checks them once per optimizer. The
/// rate stays with the model: its paper decides whether the optimizer's default is right for it.
/// </para>
/// <para>
/// A model that can be built without any argument is read as its constructor leaves it. A network needs an architecture
/// and the fixture's is a small one with settings of its own, so there the options are read as they ship: a value that
/// only a network's constructor writes into its options is not covered, and neither is one inside a training loop.
/// </para>
/// </remarks>
internal static class TrainingDefaultsGate
{
    // What describes a training recipe on an optimizer's options. Other settings (caches, line search) are left out.
    private static readonly string[] OptimizerSettings =
    {
        "InitialLearningRate", "LearningRate", "Beta1", "Beta2", "Epsilon", "Momentum", "InitialMomentum", "WeightDecay", "Rho",
        "Decay", "DecayRate", "Alpha", "UseAMSGrad", "UseNesterov", "UseAdaptiveLearningRate", "UseAdaptiveMomentum",
        "UseAdaptiveBetas", "BatchSize", "MaxIterations", "EnableGradientClipping", "MaxGradientNorm",
        "LearningRateScheduler", "Regularization",
    };

    // A network's options also hold its architecture; only what steers training is compared here.
    private static readonly Regex NetworkTrainingSetting = new(
        "LearningRate|WeightDecay|Momentum|Beta[12]$|BatchSize|Epoch|MaxIterations|TrainingSteps|Warmup|Dropout|GradNorm"
        + "|GradientNorm|GradientClip|LabelSmoothing|Optimizer|Scheduler",
        RegexOptions.CultureInvariant);

    // The length of a schedule goes with its warmup: restoring only one of them gave EMA-VFI 2000 warmup steps out of 100.
    private static readonly Regex ScheduleLength = new("^(TotalSteps|(Total|Training|Cosine)Iterations)$", RegexOptions.CultureInvariant);

    /// <summary>Checks a network: the optimizer it steps with and the training settings of its options.</summary>
    internal static void CheckNetwork<T>(Type fixture, string testMethod, NeuralNetworkBase<T> network)
    {
        var settings = new SortedDictionary<string, string>(StringComparer.Ordinal);
        var declared = new HashSet<string>(StringComparer.Ordinal);
        UseShippedTrainingSettings(network.GetOptions());
        var optimizer = network.ResolveTrainingOptimizer();
        PrepareSchedule(optimizer);
        var optimizerOptions = optimizer.GetOptions();
        if (DeclaredRecipe(network.GetType(), optimizer, optimizerOptions) is { } stated)
        {
            // The declaration is a source for the values it states only; the others need one of their own.
            settings["Optimizer"] = DescribeOptimizer(optimizer, optimizerOptions, stated.Contains);
            string others = DescribeOptimizer(optimizer, optimizerOptions, name => !stated.Contains(name));
            if (!others.EndsWith("()", StringComparison.Ordinal)) settings["OptimizerSettingsWithoutDeclaration"] = others;
            declared.Add("Optimizer");
        }
        else
        {
            settings["Optimizer"] = DescribeOptimizer(optimizer, optimizerOptions, _ => true);
        }

        AddOptions(network.GetOptions(), shipped: null, NetworkTrainingSetting.IsMatch, settings, declared);
        Check(fixture, testMethod, network.GetType(), settings, declared);
    }

    /// <summary>
    /// Checks that a network trains the way its own class says its paper does, and on a loss that fits its task.
    /// </summary>
    /// <remarks>
    /// The optimizer factory writes a broken recipe into a report that nobody has to read: GraphAttentionNetwork declared
    /// an L2 of 0.0005 its optimizer never applied. GraphIsomorphismNetwork classified with squared error on raw scores.
    /// Both still lowered their training loss, so no other family check saw it.
    /// </remarks>
    internal static void CheckRecipeAndLoss<T>(Type fixture, string testMethod, NeuralNetworkBase<T> network)
    {
        string model = PaperFidelityResultLog.ModelKey(network.GetType());
        // A report is written when the optimizer is built, and a model may build it on first use (BasicVSR).
        _ = network.ResolveTrainingOptimizer();
        var recipe = PaperOptimizerFactory.ReportsFor(network)
            .SelectMany(report => report.Unhonoured.Where(problem => !SetByFixture(network.GetOptions(), problem)).Select(problem => (Entry: Printable(problem), report.Source)))
            .GroupBy(gap => gap.Entry, StringComparer.Ordinal).ToDictionary(g => g.Key, g => g.First().Source, StringComparer.Ordinal);

        var loss = new Dictionary<string, string>(StringComparer.Ordinal);
        string lossName = SimpleName(network.DefaultLossFunction.GetType());
        // The architecture is the fixture's; the model's own tasks say whether it classifies.
        bool lossMeasured = network.GetType().GetCustomAttributes<ModelTaskAttribute>().Any(a => a.Task == ModelTask.Classification)
            && IsClassification(network.Architecture.TaskType);
        string lossTask = network.Architecture.TaskType + "=";
        if (lossMeasured && IsRegressionLoss(lossName)
            && !ModelGateRecords.Sourced.Any(r => r.Model == model && r.Setting == "Loss" && r.Value == lossName))
        {
            loss[$"{network.Architecture.TaskType}={lossName}"] =
                "a classifier trains on a regression loss; use a classification loss, or record the paper's in ModelDone/TrainingDefaults.tsv";
        }

        foreach (var gap in recipe.Concat(loss))
            PaperFidelityResultLog.Record(PaperFidelityCheck.RecipeAndLoss, fixture, model, gap.Key, "Contradicted", gap.Value, testMethod);
        if (recipe.Count + loss.Count == 0)
            PaperFidelityResultLog.Record(PaperFidelityCheck.RecipeAndLoss, fixture, model, "", "Matches", null, testMethod);
        // A listed entry is repaired only when the shipped model no longer produces it: not when this fixture set the value
        // the entry compares, nor when it built the model for another task than the entry's.
        var live = network.GetOptions();
        ModelGateRecords.Enforce(model,
            (ModelGateRecords.RecipeGate, recipe, entry => !SetByFixture(live, entry)),
            (ModelGateRecords.LossGate, loss, entry => lossMeasured && entry.StartsWith(lossTask, StringComparison.Ordinal)));
    }

    /// <summary>True when the test fixture, and not the shipped model, chose the value that differs from the paper's.</summary>
    private static bool SetByFixture(ModelOptions? live, string problem)
    {
        var named = StatedSetting.Match(problem);
        if (!named.Success || live is null || Shipped(live.GetType()) is not { } shipped) return false;
        // Some options say which rate they mean, such as PeakLearningRate.
        return live.GetType().GetProperties(BindingFlags.Instance | BindingFlags.Public)
            .Where(p => p.CanRead && p.GetIndexParameters().Length == 0 && (p.PropertyType == typeof(double) || p.PropertyType == typeof(double?))
                && (p.Name == named.Groups[1].Value || p.Name == "Peak" + named.Groups[1].Value))
            .Any(p => !Equals(p.GetValue(live), p.GetValue(shipped)));
    }

    private static readonly Regex StatedSetting = new(@"^the paper states (\w+) \S+ but this model (?:builds|applies)", RegexOptions.CultureInvariant);

    internal static bool IsClassification(NeuralNetworkTaskType task) => task is NeuralNetworkTaskType.BinaryClassification
        or NeuralNetworkTaskType.MultiClassClassification or NeuralNetworkTaskType.MultiLabelClassification
        or NeuralNetworkTaskType.SequenceClassification or NeuralNetworkTaskType.ImageClassification;

    internal static bool IsRegressionLoss(string loss) => loss is "MeanSquaredErrorLoss" or "MeanAbsoluteErrorLoss"
        or "RootMeanSquaredErrorLoss" or "HuberLoss" or "LogCoshLoss" or "QuantileLoss";

    /// <summary>Checks a model whose options hold nothing but its training settings: every one of them.</summary>
    internal static void CheckModel(Type fixture, string testMethod, object model)
    {
        if (OptionsOf(model) is not { } options) return;
        var settings = new SortedDictionary<string, string>(StringComparer.Ordinal);
        var declared = new HashSet<string>(StringComparer.Ordinal);
        AddOptions(options, OptionsWithoutArguments(model.GetType()), _ => true, settings, declared);
        Check(fixture, testMethod, model.GetType(), settings, declared);
    }

    /// <summary>Checks what an optimizer uses when a model says nothing about it.</summary>
    internal static void CheckOptimizer(Type fixture, string testMethod, Type optimizer, object shipped)
    {
        var settings = new SortedDictionary<string, string>(StringComparer.Ordinal);
        foreach (string name in OptimizerSettings)
        {
            if (Setting(shipped, name) is { } text) settings[name] = text;
        }

        Check(fixture, testMethod, optimizer, settings, new HashSet<string>(StringComparer.Ordinal));
    }

    // The factory uses a holding schedule until it knows the run length. Inspect the
    // schedule a bounded run installs, using the fixture in RecipeScheduleRunLengthTests.
    // BeginTrainingRun preserves caller-provided schedules and does not take a training step.
    internal static void PrepareSchedule<T>(IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        if (optimizer is GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>> scheduled)
            scheduled.BeginTrainingRun(steps: 324, epochs: 12);
    }

    private static ModelOptions? OptionsOf(object model) => model switch
    {
        IConfigurableModel<double> inDouble => inDouble.GetOptions(),
        IConfigurableModel<float> inFloat => inFloat.GetOptions(),
        _ => null,
    };

    /// <summary>The options of a model built without any argument, or null when it cannot be built that way.</summary>
    private static ModelOptions? OptionsWithoutArguments(Type model)
    {
        var constructor = model.GetConstructors().Where(c => c.GetParameters().All(p => p.IsOptional))
            .OrderBy(c => c.GetParameters().Length).FirstOrDefault();
        if (constructor is null) return null;
        var arguments = constructor.GetParameters().Select(_ => Type.Missing).ToArray();
        var built = constructor.Invoke(BindingFlags.OptionalParamBinding, null, arguments, CultureInfo.InvariantCulture);
        try { return OptionsOf(built); }
        finally { (built as IDisposable)?.Dispose(); }
    }

    // The execution budget is defined by the runtime. Resolve this source value
    // only for the worker limit and keep reporting the actual observed integer.
    internal static string SourceValue(string setting, string recorded)
        => setting == "Options.MaxDegreeOfParallelism" && recorded == "Environment.ProcessorCount"
            ? Environment.ProcessorCount.ToString(CultureInfo.InvariantCulture)
            : recorded;

    private static void Check(Type fixture, string testMethod, Type modelType,
        SortedDictionary<string, string> settings, HashSet<string> declared)
    {
        string model = PaperFidelityResultLog.ModelKey(modelType);
        var gaps = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var setting in settings)
        {
            var records = ModelGateRecords.Sourced.Where(r => r.Model == model && r.Setting == setting.Key).ToList();
            string? problem = null;
            if (records.Count > 0)
            {
                if (records.All(r => SourceValue(setting.Key, r.Value) != setting.Value))
                {
                    problem = "differs from the recorded " + string.Join(" / ", records.Select(r => $"{r.Value} ({r.Source})"));
                }
            }
            else if (!declared.Contains(setting.Key))
            {
                problem = "has no recorded source; read the paper or the reference implementation and add it to ModelDone/TrainingDefaults.tsv";
            }

            string entry = setting.Key + "=" + setting.Value;
            if (problem is not null) gaps[entry] = problem;
            PaperFidelityResultLog.Record(PaperFidelityCheck.TrainingDefaults, fixture, model, entry,
                problem is null ? "Matches" : "NoSource", problem, testMethod);
        }

        // Another fixture may build the same model with other options, so an entry is gone only when its setting is
        // gone or its value has a source now.
        ModelGateRecords.Enforce(ModelGateRecords.DefaultsGate, model, gaps, entry =>
        {
            string name = entry.Split(new[] { '=' }, 2)[0];
            return !settings.TryGetValue(name, out var value) || entry == name + "=" + value;
        });
    }

    private static void AddOptions(ModelOptions? live, ModelOptions? shipped, Func<string, bool> include,
        SortedDictionary<string, string> settings, HashSet<string> declared)
    {
        if (live is null) return;
        var type = live.GetType();
        object? defaults = shipped is not null && type.IsInstanceOfType(shipped) ? shipped : Shipped(type);
        var paper = PaperDefaultsHarness.Declarations(type).ToDictionary(d => d.Property.Name, d => d.Declaration.Value, StringComparer.Ordinal);
        foreach (var property in type.GetProperties(BindingFlags.Instance | BindingFlags.Public)
            .Where(p => p.CanRead && p.SetMethod is { IsPublic: true } && p.GetIndexParameters().Length == 0
                && p.Name != nameof(ModelOptions.Seed)
                && p.Name is not ("ForecastSampling" or "TimeSeriesDecomposition" or "FinancialMetric")
                && include(p.Name))
            .GroupBy(p => p.Name, StringComparer.Ordinal).Select(g => g.First()))
        {
            object? value = property.GetValue(defaults ?? live);
            // Every model inherits the weight average, which ships turned off. A model that turns it on needs a source.
            if (property.Name == nameof(ModelOptions.EmaDecay) && value is 0.0) continue;
            if (property.Name == nameof(ModelOptions.EvalWithEmaWeights) && value is false) continue;
            string? text = Describe(value);
            if (text is null) continue;
            string name = "Options." + property.Name;
            settings[name] = text;
            // GeneratedPaperDefaultsTests holds a [PaperDefault] to its value; here it only counts as the source.
            if (defaults is not null && paper.TryGetValue(property.Name, out var stated) && PaperDefaultsHarness.Matches(stated, value))
                declared.Add(name);
        }
    }

    /// <summary>
    /// Puts the training settings back to what the options ship. A fixture raises a rate or drops a warm-up so a few steps
    /// show an effect, and an optimizer that is built on first use would report those as the model's defaults.
    /// </summary>
    private static void UseShippedTrainingSettings(ModelOptions? live)
    {
        if (live is null || Shipped(live.GetType()) is not { } shipped) return;
        foreach (var property in live.GetType().GetProperties(BindingFlags.Instance | BindingFlags.Public)
            .Where(p => p.CanRead && p.SetMethod is { IsPublic: true } && p.GetIndexParameters().Length == 0
                && (p.PropertyType.IsPrimitive || p.PropertyType.IsEnum)
                && (NetworkTrainingSetting.IsMatch(p.Name) || ScheduleLength.IsMatch(p.Name))))
        {
            property.SetValue(live, property.GetValue(shipped));
        }
    }

    /// <summary>What the options ship without any setting, or null when they cannot be built that way.</summary>
    private static object? Shipped(Type options)
    {
        if (options.GetConstructor(Type.EmptyTypes) is null) return null;
        return Activator.CreateInstance(options);
    }

    private static string DescribeOptimizer(object optimizer, object options, Func<string, bool> include)
    {
        object? shipped = Shipped(options.GetType());
        var parts = new List<string>();
        foreach (string name in OptimizerSettings.Where(include))
        {
            if (Setting(options, name) is not { } text) continue;
            if (name is "InitialLearningRate" or "LearningRate" || shipped is null || Setting(shipped, name) != text)
                parts.Add(name + "=" + text);
        }

        return SimpleName(optimizer.GetType()) + "(" + string.Join(", ", parts) + ")";
    }

    private static string? Setting(object options, string name)
    {
        var property = options.GetType().GetProperties(BindingFlags.Instance | BindingFlags.Public)
            .Where(p => p.Name == name && p.CanRead && p.GetIndexParameters().Length == 0)
            .OrderByDescending(p => InheritanceDepth(p.DeclaringType)).FirstOrDefault();
        return property is null ? null : Describe(property.GetValue(options));
    }

    private static int InheritanceDepth(Type? type)
    {
        int depth = 0;
        for (; type is not null; type = type.BaseType) depth++;
        return depth;
    }

    /// <summary>The settings that a cited <c>[PaperOptimizer]</c> of the model states as the optimizer has them, or null
    /// when no declaration fits the optimizer.</summary>
    private static HashSet<string>? DeclaredRecipe(Type model, object optimizer, object options)
    {
        string kind = SimpleName(optimizer.GetType());
        if (kind.EndsWith("Optimizer", StringComparison.Ordinal)) kind = kind.Substring(0, kind.Length - "Optimizer".Length);
        foreach (var recipe in model.GetCustomAttributes<PaperOptimizerAttribute>(inherit: true))
        {
            // A recipe that names only the optimizer says nothing about the rate, so it is no source for it.
            if (string.IsNullOrWhiteSpace(recipe.Source) || double.IsNaN(recipe.LearningRate)
                || !string.Equals(recipe.Optimizer.ToString(), kind, StringComparison.OrdinalIgnoreCase)) continue;
            var values = new (double Declared, string[] Names)[]
            {
                (recipe.LearningRate, new[] { "InitialLearningRate" }),
                (recipe.WeightDecay, new[] { "WeightDecay" }),
                (recipe.Beta1, new[] { "Beta1" }),
                (recipe.Beta2, new[] { "Beta2" }),
                (recipe.Epsilon, new[] { "Epsilon" }),
                (recipe.Momentum, new[] { "Momentum", "InitialMomentum" }),
            }.Where(value => !double.IsNaN(value.Declared)).ToList();
            if (!values.All(value => States(options, value.Declared, value.Names)) || !StatesTheClip(options, recipe.MaxGradientNorm)) continue;
            var stated = new HashSet<string>(values.SelectMany(value => value.Names), StringComparer.Ordinal);
            if (stated.Contains("WeightDecay") && CoupledWeightDecay(options) != 0) stated.Add("Regularization");
            if (!double.IsNaN(recipe.MaxGradientNorm)) stated.UnionWith(new[] { "EnableGradientClipping", "MaxGradientNorm" });
            return stated;
        }

        return null;
    }

    // A declared norm of 0 says that the authors do not clip.
    private static bool StatesTheClip(object options, double declared)
    {
        if (double.IsNaN(declared)) return true;
        bool clips = Setting(options, "EnableGradientClipping") == bool.TrueString;
        return declared == 0 ? !clips : clips && States(options, declared, "MaxGradientNorm");
    }

    private static bool States(object options, double declared, params string[] names)
    {
        foreach (string name in names)
        {
            object? value = options.GetType().GetProperties(BindingFlags.Instance | BindingFlags.Public)
                .Where(p => p.Name == name && p.CanRead).OrderByDescending(p => InheritanceDepth(p.DeclaringType))
                .FirstOrDefault()?.GetValue(options);
            if (value is not null) return PaperDefaultsHarness.Matches(declared, value);
        }

        if (!names.Contains("WeightDecay")) return false;

        // Plain Adam and SGD have no weight decay setting: a paper's decay reaches them as L2 regularization, and none is 0.
        return CoupledWeightDecay(options) == declared;
    }

    private static double CoupledWeightDecay(object options)
    {
        bool applied = options.GetType().GetProperty("RegularizationExplicitlySet", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)?.GetValue(options) is true;
        object? regularization = applied ? options.GetType().GetProperty("Regularization")?.GetValue(options) : null;
        return regularization?.GetType().GetMethod("GetOptions", Type.EmptyTypes)?.Invoke(regularization, null)
            is AiDotNet.Models.RegularizationOptions { Type: AiDotNet.Enums.RegularizationType.L2 } l2 ? l2.Strength : 0.0;
    }

    /// <summary>A setting as text: a number, a name, a short list, or the type of a component such as an inner model.</summary>
    internal static string? Describe(object? value)
    {
        if (value is null) return "null";
        var type = value.GetType();
        if (value is string text) return Printable(text);
        if (type.IsEnum || type.IsPrimitive || value is decimal) return Printable(ModelGateRecords.Text(value));
        if (value is Delegate) return null;
        if (value is IEnumerable items && (type.IsArray || type.Namespace?.StartsWith("AiDotNet", StringComparison.Ordinal) != true))
        {
            var parts = items.Cast<object?>().Take(17).Select(Describe).ToList();
            return parts.Count > 16 ? null : "[" + string.Join(", ", parts) + "]";
        }

        return type.Namespace?.StartsWith("AiDotNet", StringComparison.Ordinal) == true ? SimpleName(type) : null;
    }

    private static string Printable(string text) => text.Replace('\t', ' ').Replace('\r', ' ').Replace('\n', ' ').Replace('|', '/');

    private static string SimpleName(Type type)
    {
        int arity = type.Name.IndexOf('`');
        return arity < 0 ? type.Name : type.Name.Substring(0, arity);
    }
}
