using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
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
/// Not covered: a default that exists only inside a constructor or a training loop and shows in neither object.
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

    /// <summary>Checks a network: the optimizer it steps with and the training settings of its options.</summary>
    internal static void CheckNetwork<T>(Type fixture, string testMethod, NeuralNetworkBase<T> network)
    {
        var settings = new SortedDictionary<string, string>(StringComparer.Ordinal);
        var declared = new HashSet<string>(StringComparer.Ordinal);
        var optimizer = network.ResolveTrainingOptimizer();
        var optimizerOptions = optimizer.GetOptions();
        settings["Optimizer"] = DescribeOptimizer(optimizer, optimizerOptions);
        if (IsDeclaredRecipe(network.GetType(), optimizer, optimizerOptions)) declared.Add("Optimizer");
        AddOptions(network.GetOptions(), NetworkTrainingSetting.IsMatch, settings, declared);
        Check(fixture, testMethod, network.GetType(), settings, declared);
    }

    /// <summary>Checks a model whose options hold nothing but its training settings: every one of them.</summary>
    internal static void CheckModel(Type fixture, string testMethod, object model)
    {
        if (model is not IConfigurableModel<double> && model is not IConfigurableModel<float>) return;
        var options = model is IConfigurableModel<double> inDouble ? inDouble.GetOptions() : ((IConfigurableModel<float>)model).GetOptions();
        var settings = new SortedDictionary<string, string>(StringComparer.Ordinal);
        var declared = new HashSet<string>(StringComparer.Ordinal);
        AddOptions(options, _ => true, settings, declared);
        Check(fixture, testMethod, model.GetType(), settings, declared);
    }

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
                if (records.All(r => r.Value != setting.Value))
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

    private static void AddOptions(ModelOptions? live, Func<string, bool> include,
        SortedDictionary<string, string> settings, HashSet<string> declared)
    {
        if (live is null) return;
        var type = live.GetType();
        var shipped = Shipped(type);
        var paper = PaperDefaultsHarness.Declarations(type).ToDictionary(d => d.Property.Name, d => d.Declaration.Value, StringComparer.Ordinal);
        foreach (var property in type.GetProperties(BindingFlags.Instance | BindingFlags.Public)
            .Where(p => p.CanRead && p.SetMethod is { IsPublic: true } && p.GetIndexParameters().Length == 0
                && p.Name != nameof(ModelOptions.Seed) && include(p.Name))
            .GroupBy(p => p.Name, StringComparer.Ordinal).Select(g => g.First()))
        {
            object? value = property.GetValue(shipped ?? live);
            string? text = Describe(value);
            if (text is null) continue;
            string name = "Options." + property.Name;
            settings[name] = text;
            // GeneratedPaperDefaultsTests holds a [PaperDefault] to its value; here it only counts as the source.
            if (shipped is not null && paper.TryGetValue(property.Name, out var stated) && PaperDefaultsHarness.Matches(stated, value))
                declared.Add(name);
        }
    }

    /// <summary>What the options ship without any setting, or null when they cannot be built that way.</summary>
    private static object? Shipped(Type options)
    {
        if (options.GetConstructor(Type.EmptyTypes) is null) return null;
        return Activator.CreateInstance(options);
    }

    private static string DescribeOptimizer(object optimizer, object options)
    {
        var parts = new List<string>();
        foreach (string name in OptimizerSettings)
        {
            var property = options.GetType().GetProperties(BindingFlags.Instance | BindingFlags.Public)
                .Where(p => p.Name == name && p.CanRead && p.GetIndexParameters().Length == 0)
                .OrderByDescending(p => InheritanceDepth(p.DeclaringType)).FirstOrDefault();
            if (property is null) continue;
            string? text = Describe(property.GetValue(options));
            if (text is not null) parts.Add(name + "=" + text);
        }

        return SimpleName(optimizer.GetType()) + "(" + string.Join(", ", parts) + ")";
    }

    private static int InheritanceDepth(Type? type)
    {
        int depth = 0;
        for (; type is not null; type = type.BaseType) depth++;
        return depth;
    }

    /// <summary>Whether a cited <c>[PaperOptimizer]</c> of the model states every value it declares as the optimizer has it.</summary>
    private static bool IsDeclaredRecipe(Type model, object optimizer, object options)
    {
        string kind = SimpleName(optimizer.GetType());
        if (kind.EndsWith("Optimizer", StringComparison.Ordinal)) kind = kind.Substring(0, kind.Length - "Optimizer".Length);
        return model.GetCustomAttributes<PaperOptimizerAttribute>(inherit: true).Any(recipe =>
            !string.IsNullOrWhiteSpace(recipe.Source)
            && string.Equals(recipe.Optimizer.ToString(), kind, StringComparison.OrdinalIgnoreCase)
            // A recipe that names only the optimizer says nothing about the rate, so it is no source for it.
            && !double.IsNaN(recipe.LearningRate)
            && States(options, recipe.LearningRate, "InitialLearningRate")
            && States(options, recipe.WeightDecay, "WeightDecay")
            && States(options, recipe.Beta1, "Beta1")
            && States(options, recipe.Beta2, "Beta2")
            && States(options, recipe.Epsilon, "Epsilon")
            && States(options, recipe.Momentum, "Momentum", "InitialMomentum"));
    }

    private static bool States(object options, double declared, params string[] names)
    {
        if (double.IsNaN(declared)) return true;
        foreach (string name in names)
        {
            object? value = options.GetType().GetProperties(BindingFlags.Instance | BindingFlags.Public)
                .Where(p => p.Name == name && p.CanRead).OrderByDescending(p => InheritanceDepth(p.DeclaringType))
                .FirstOrDefault()?.GetValue(options);
            if (value is not null) return PaperDefaultsHarness.Matches(declared, value);
        }

        return false;
    }

    /// <summary>A setting as text: a number, a name, a short list, or the type of a component such as an inner model.</summary>
    private static string? Describe(object? value)
    {
        if (value is null) return "null";
        var type = value.GetType();
        if (value is string text) return Printable(text);
        if (type.IsEnum || type.IsPrimitive || value is decimal) return Printable(ModelGateRecords.Text(value));
        if (value is Delegate) return null;
        if (value is IEnumerable items && type.Namespace?.StartsWith("AiDotNet", StringComparison.Ordinal) != true)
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
