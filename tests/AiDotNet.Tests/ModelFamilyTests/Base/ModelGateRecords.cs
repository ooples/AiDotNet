using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// The two checked-in files the model gates compare with: the training defaults with a source, and the known gaps.
/// </summary>
/// <remarks>
/// <para>
/// <c>ModelDone/TrainingDefaults.tsv</c> holds one <c>model TAB setting TAB value TAB source</c> line per default whose
/// value was read in the paper or in the reference implementation.
/// </para>
/// <para>
/// <c>ModelDone/ModelGateBaseline.txt</c> holds the gaps that existed when the gates were introduced, one
/// <c>1 TAB gate|model|entry</c> line each. It may only shrink (tools/ModelDone/Compare-KnownProblems.ps1). An unsourced
/// default is listed with its value, so changing the value makes a new entry, which is refused: a changed default needs a
/// source.
/// </para>
/// <para>
/// <c>ModelDone/ModelRecipeBaseline.txt</c> is the same list for the recipe and loss gates, kept apart because it records
/// contradictions (a model that does not train the way its own class says its paper trains) and not missing sources.
/// </para>
/// </remarks>
internal static class ModelGateRecords
{
    internal const string DefaultsGate = "Defaults";
    internal const string RecipeGate = "Recipe";
    internal const string LossGate = "Loss";
    internal const string LifecycleGate = "Lifecycle";
    internal const string UncompiledGate = "Uncompiled";
    internal const string ChangedSettingsGate = "ChangedSettings";

    private static readonly Lazy<HashSet<string>> s_known = new(() => new HashSet<string>(
        ReadLines("ModelGateBaseline.txt").Concat(ReadLines("ModelRecipeBaseline.txt")).Select(ParseKnown), StringComparer.Ordinal));

    private static readonly Lazy<IReadOnlyList<SourcedDefault>> s_sourced = new(() =>
        ReadLines("TrainingDefaults.tsv").Select(ParseSourced).ToList());

    /// <summary>The gaps on the list.</summary>
    internal static IReadOnlyCollection<string> Known => s_known.Value;

    /// <summary>The defaults with a source.</summary>
    internal static IReadOnlyList<SourcedDefault> Sourced => s_sourced.Value;

    /// <summary>
    /// Fails when a gap is not on the list, or when a listed gap of this model is gone.
    /// </summary>
    /// <param name="gate">Which gate measured the gaps.</param>
    /// <param name="model">The model's name, see <see cref="PaperFidelityResultLog.ModelKey"/>.</param>
    /// <param name="gaps">The gaps found, each with what was observed.</param>
    /// <param name="isGone">Whether a listed entry of this model that was not found again must leave the list.</param>
    internal static void Enforce(string gate, string model, IReadOnlyDictionary<string, string> gaps, Func<string, bool> isGone)
        => Enforce(model, (gate, gaps, isGone));

    /// <summary>The same for a test that measures several gates, so that one failure does not hide the other.</summary>
    internal static void Enforce(string model, params (string Gate, IReadOnlyDictionary<string, string> Gaps, Func<string, bool> IsGone)[] measured)
    {
        var added = new List<string>();
        var stale = new List<string>();
        foreach (var (gate, gaps, isGone) in measured)
        {
            string prefix = gate + "|" + model + "|";
            added.AddRange(gaps.Where(gap => !s_known.Value.Contains(prefix + gap.Key)).Select(gap => $"{prefix}{gap.Key}\n      {gap.Value}"));
            stale.AddRange(s_known.Value.Where(entry => entry.StartsWith(prefix, StringComparison.Ordinal))
                .Select(entry => entry.Substring(prefix.Length))
                .Where(entry => !gaps.ContainsKey(entry) && isGone(entry)).Select(entry => prefix + entry));
        }

        var message = new StringBuilder();
        if (added.Count > 0)
            message.Append("Not allowed, and not on the list of known gaps:\n  ").Append(string.Join("\n  ", added)).Append('\n');
        if (stale.Count > 0)
            message.Append("Repaired; remove from ModelDone/ModelGateBaseline.txt:\n  ").Append(string.Join("\n  ", stale));
        Assert.True(message.Length == 0, message.ToString());
    }

    private static string ParseKnown(string line)
    {
        var parts = line.Split(new[] { '\t' }, 2);
        if (parts.Length != 2 || parts[0] != "1" || parts[1].Split('|').Length < 3)
            throw new InvalidDataException($"ModelGateBaseline.txt: expected '1<TAB>gate|model|entry', found '{line}'.");
        return parts[1];
    }

    private static SourcedDefault ParseSourced(string line)
    {
        var parts = line.Split('\t');
        if (parts.Length != 4 || parts.Any(string.IsNullOrWhiteSpace))
            throw new InvalidDataException($"TrainingDefaults.tsv: expected 'model<TAB>setting<TAB>value<TAB>source', found '{line}'.");
        return new SourcedDefault(parts[0], parts[1], parts[2], parts[3]);
    }

    private static IEnumerable<string> ReadLines(string file)
    {
        using var stream = typeof(ModelGateRecords).Assembly.GetManifestResourceStream("ModelGates." + file)
            ?? throw new InvalidOperationException($"{file} is not embedded in the test assembly.");
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return reader.ReadToEnd().Split('\n').Select(line => line.TrimEnd('\r'))
            .Where(line => line.Length > 0 && line[0] != '#').ToList();
    }

    /// <summary>A value the way both files write it.</summary>
    internal static string Text(object? value) => value switch
    {
        null => "null",
        double number => number.ToString("R", CultureInfo.InvariantCulture),
        float number => number.ToString("R", CultureInfo.InvariantCulture),
        IFormattable formattable => formattable.ToString(null, CultureInfo.InvariantCulture),
        _ => value.ToString() ?? string.Empty,
    };

    /// <summary>One default whose value was read at its source.</summary>
    internal sealed class SourcedDefault
    {
        internal SourcedDefault(string model, string setting, string value, string source)
        {
            Model = model;
            Setting = setting;
            Value = value;
            Source = source;
        }

        internal string Model { get; }

        internal string Setting { get; }

        internal string Value { get; }

        internal string Source { get; }
    }
}
