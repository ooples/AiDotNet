using System.Globalization;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Regularization;

namespace AiDotNet;

/// <content>
/// Puts the values of a hyperparameter search into the optimizer, and refuses a search over settings that it does not have.
/// </content>
public partial class AiModelBuilder<T, TInput, TOutput>
{
    /// <summary>
    /// Refuses a search with a name or a value that the optimizer cannot take, before the first trial. Every one is named
    /// in the same error.
    /// </summary>
    /// <exception cref="NotSupportedException">The optimizer cannot take one or more of the searched values.</exception>
    private void RequireTunableSettings(
        IOptimizer<T, TInput, TOutput> optimizer, IFullModel<T, TInput, TOutput> model, HyperparameterSearchSpace space)
    {
        var refused = new List<string>();
        var nameOfSetting = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var entry in space.Parameters)
        {
            foreach (object? value in BoundaryValues(entry.Value))
            {
                string? refusal = FindTunedSetting(optimizer, entry.Key, value, out var setting);
                if (refusal is null && setting is { } property
                    && entry.Value is ContinuousDistribution && IsWholeNumber(property.PropertyType))
                {
                    refusal = $"{property.Name} takes whole numbers only; use {nameof(HyperparameterSearchSpace.AddInteger)}.";
                }

                refusal ??= FindRejection(optimizer, model, entry.Key, value);
                if (refusal is null) continue;
                refused.Add($"'{entry.Key}': {refusal}");
                break;
            }

            if (FindTunedSetting(optimizer, entry.Key, BoundaryValues(entry.Value).FirstOrDefault(), out var found) is not null)
                continue;
            string key = found?.Name ?? PenaltySetting;
            if (nameOfSetting.TryGetValue(key, out string? other))
                refused.Add($"'{entry.Key}' and '{other}' both set {key}, so one of them would have no effect.");
            else
                nameOfSetting.Add(key, entry.Key);
        }

        if (refused.Count > 0)
        {
            throw new NotSupportedException(
                $"{nameof(ConfigureHyperparameterOptimizer)}: {ModelName(optimizer)} cannot take these searched values. " +
                string.Join(" ", refused));
        }
    }

    private const string PenaltySetting = nameof(GradientBasedOptimizerOptions<T, TInput, TOutput>.Regularization);

    private static IEnumerable<object?> BoundaryValues(ParameterDistribution distribution) => distribution switch
    {
        ContinuousDistribution range => new object?[] { range.Min, range.Max },
        IntegerDistribution range => new object?[] { range.Min, range.Max },
        CategoricalDistribution choices => choices.Choices,
        _ => new object?[] { distribution.Sample(AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(0)) },
    };

    /// <summary>Why the optimizer's options or its constructor reject the value, or null. The configured optimizer is not changed.</summary>
    private string? FindRejection(
        IOptimizer<T, TInput, TOutput> optimizer, IFullModel<T, TInput, TOutput> model, string name, object? value)
    {
        var copy = CreateFoldOptimizer(model, optimizer);
        try
        {
            if (!ReferenceEquals(copy, optimizer))
            {
                SetTunedValue(copy, name, value);
                CloneEngine.RebuildOptimizer(copy, model);
            }
            else if (FindTunedSetting(optimizer, name, value, out var setting) is null && setting is not null)
            {
                // An optimizer that cannot be copied only has its options tried out.
                SetOption(CloneEngine.CopyConfiguration(optimizer.GetOptions()), setting, name, value);
            }

            return null;
        }
        catch (InvalidOperationException ex)
        {
            return $"the value {Describe(value)} is rejected: {ex.InnerException?.Message ?? ex.Message}";
        }
    }

    /// <summary>
    /// Sets the values of a trial on the optimizer's options, and a tuned penalty on the optimizer itself as well.
    /// </summary>
    private static void ApplyTrialHyperparameters(
        IOptimizer<T, TInput, TOutput> optimizer, Dictionary<string, object> trialHyperparameters)
    {
        foreach (var entry in trialHyperparameters) SetTunedValue(optimizer, entry.Key, entry.Value);
    }

    /// <exception cref="InvalidOperationException">The optimizer cannot take the value.</exception>
    private static void SetTunedValue(IOptimizer<T, TInput, TOutput> optimizer, string name, object? value)
    {
        if (FindTunedSetting(optimizer, name, value, out var setting) is { } refusal)
            throw new InvalidOperationException($"{ModelName(optimizer)} cannot take the searched value '{name}': {refusal}");

        if (setting is null)
        {
            SetTunedPenalty(optimizer, name, value);
            return;
        }

        SetOption(optimizer.GetOptions(), setting, name, value);
        // The optimizer steps with its own penalty, which the builder can have set.
        if (value is IRegularization<T, TInput, TOutput> penalty && setting.Name == PenaltySetting)
            GradientOptimizer(optimizer)?.SetRegularization(penalty);
    }

    private static void SetOption(object options, PropertyInfo setting, string name, object? value)
    {
        TryConvertTunedValue(value, setting.PropertyType, out object? converted);
        try
        {
            setting.SetValue(options, converted);
        }
        catch (TargetInvocationException ex)
        {
            throw new InvalidOperationException(
                $"{ModelName(options)} rejects {Describe(value)} for '{name}': {ex.InnerException?.Message ?? ex.Message}",
                ex.InnerException ?? ex);
        }

        // Some options silently limit a value to their range, and the search would report the value it asked for.
        if (setting.CanRead && !Equals(setting.GetValue(options), converted))
            throw new InvalidOperationException($"{ModelName(options)} does not keep {Describe(value)} for '{name}'.");
    }

    /// <summary>
    /// Finds the option that a searched name stands for. A name that is an option of this optimizer means that option;
    /// other spellings follow. <paramref name="setting"/> stays null for the optimizer's penalty.
    /// </summary>
    /// <returns>Why the optimizer cannot take the value, or null when it can.</returns>
    private static string? FindTunedSetting(
        IOptimizer<T, TInput, TOutput> optimizer, string name, object? value, out PropertyInfo? setting)
    {
        string plain = PlainName(name);
        var options = optimizer.GetOptions().GetType();
        setting = null;
        if (!NamesPenaltyStrength(plain) || value is IRegularization<T, TInput, TOutput>)
        {
            setting = FindOption(options, plain) ?? (OtherSpelling(plain) is { } other ? FindOption(options, other) : null);
        }
        else if (plain == "weightdecay")
        {
            setting = FindOption(options, plain);
        }

        // An iteration of an evolutionary method is a generation: both names mean the limit that the method reads.
        if (setting?.Name is "MaxIterations" or "MaxGenerations" && UnwrapOptimizer(optimizer) is { } known)
            setting = FindOption(options, PlainName(known.RunLengthSetting));

        if (setting is not null)
        {
            return TryConvertTunedValue(value, setting.PropertyType, out _)
                ? null
                : $"{setting.Name} cannot be set to {Describe(value)}.";
        }

        if (!NamesPenaltyStrength(plain) || GradientOptimizer(optimizer) is not { } gradient)
            return $"{ModelName(options)} has no such setting.";
        if (!TryConvertTunedValue(value, typeof(double), out object? strength))
            return $"a penalty strength cannot be {Describe(value)}.";
        return PenaltyWithStrength(gradient, plain, (double)(strength ?? 0.0)) is null
            ? $"the optimizer's penalty is {ModelName(gradient.ActiveRegularization)}, which has no such strength."
            : null;
    }

    private static string PlainName(string name) => name.ToLowerInvariant().Replace("_", "").Replace("-", "");

    private static string ModelName(Type type) => type.Name.Split('`')[0];

    private static string Describe(object? value)
        => value is null ? "null" : $"'{Convert.ToString(value, CultureInfo.InvariantCulture)}'";

    private static GradientBasedOptimizerBase<T, TInput, TOutput>? GradientOptimizer(IOptimizer<T, TInput, TOutput> optimizer)
        => UnwrapOptimizer(optimizer) as GradientBasedOptimizerBase<T, TInput, TOutput>;

    private static bool NamesPenaltyStrength(string plain)
        => plain is "weightdecay" or "l2regularization" or "regularization" or "regularizationstrength";

    private static string? OtherSpelling(string plain) => plain switch
    {
        "learningrate" or "lr" => "initiallearningrate",
        "iterations" or "epochs" or "maxepochs" => "maxiterations",
        "tol" or "convergencetolerance" => "tolerance",
        "patience" => "earlystoppingpatience",
        "b1" => "beta1",
        "b2" => "beta2",
        "eps" => "epsilon",
        "momentum" => "initialmomentum",
        "lrdecay" or "decay" => "learningratedecay",
        "minlr" => "minlearningrate",
        "maxlr" => "maxlearningrate",
        "batch" => "batchsize",
        "clipnorm" or "gradientclipnorm" => "maxgradientnorm",
        "clipvalue" or "gradientclipvalue" => "maxgradientvalue",
        _ => null,
    };

    /// <summary>The writable public option with this name, from the most derived class that declares one.</summary>
    private static PropertyInfo? FindOption(Type options, string plain)
    {
        for (Type? type = options; type is not null; type = type.BaseType)
        {
            foreach (var property in type.GetProperties(BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly))
            {
                if (PlainName(property.Name) == plain && property.GetSetMethod() is not null && property.GetIndexParameters().Length == 0)
                    return property;
            }
        }

        return null;
    }

    private static bool IsWholeNumber(Type type)
    {
        var code = Type.GetTypeCode(Nullable.GetUnderlyingType(type) ?? type);
        return code is >= TypeCode.SByte and <= TypeCode.UInt64;
    }

    /// <summary>Converts a searched value without changing it: 16.5 is not a batch size, and neither is "large".</summary>
    private static bool TryConvertTunedValue(object? value, Type targetType, out object? converted)
    {
        converted = value;
        var type = Nullable.GetUnderlyingType(targetType);
        if (value is null) return type is not null;
        type ??= targetType;
        if (type.IsInstanceOfType(value)) return true;
        if (value is not IConvertible || type.IsEnum || !typeof(IConvertible).IsAssignableFrom(type)) return false;
        try
        {
            converted = Convert.ChangeType(value, type, CultureInfo.InvariantCulture);
            return value is string || !(IsWholeNumber(type) || type == typeof(bool))
                || Convert.ToDouble(converted, CultureInfo.InvariantCulture).Equals(Convert.ToDouble(value, CultureInfo.InvariantCulture));
        }
        catch (Exception ex) when (ex is FormatException or InvalidCastException or OverflowException)
        {
            return false;
        }
    }

    private static void SetTunedPenalty(IOptimizer<T, TInput, TOutput> optimizer, string name, object? value)
    {
        TryConvertTunedValue(value, typeof(double), out object? converted);
        if (GradientOptimizer(optimizer) is not { } gradient || converted is not double strength
            || PenaltyWithStrength(gradient, PlainName(name), strength) is not { } penalty)
        {
            throw new InvalidOperationException($"{ModelName(optimizer)} has no penalty that '{name}' can set.");
        }

        // The penalty is replaced, not changed: the caller's other optimizers can share the same object.
        if (gradient.GetOptions() is GradientBasedOptimizerOptions<T, TInput, TOutput> options) options.Regularization = penalty;
        if (gradient.GetOptions() is ProximalGradientDescentOptimizerOptions<T, TInput, TOutput> { RegularizationStrength: not null } proximal)
            proximal.RegularizationStrength = strength; // It overrides the strength of the penalty itself.
        gradient.SetRegularization(penalty);
    }

    /// <summary>
    /// The optimizer's penalty at another strength. Weight decay and L2 strength stand for an L2 penalty and replace only a
    /// default one; a general strength keeps the kind of penalty.
    /// </summary>
    private static IRegularization<T, TInput, TOutput>? PenaltyWithStrength(
        GradientBasedOptimizerBase<T, TInput, TOutput> optimizer, string plain, double strength)
    {
        var current = optimizer.ActiveRegularization;
        var options = ProximalGradientDescentOptimizer<T, TInput, TOutput>.CloneWithStrength(current.GetOptions(), strength);
        bool wantsL2 = plain is "weightdecay" or "l2regularization";
        if (current is L2Regularization<T, TInput, TOutput>) return new L2Regularization<T, TInput, TOutput>(options);
        if (current is NoRegularization<T, TInput, TOutput> || (wantsL2 && !optimizer.RegularizationExplicitlyConfigured))
        {
            return new L2Regularization<T, TInput, TOutput>(
                new RegularizationOptions { Type = RegularizationType.L2, Strength = strength, L1Ratio = 0.0 });
        }

        if (wantsL2) return null;
        return current switch
        {
            L1Regularization<T, TInput, TOutput> => new L1Regularization<T, TInput, TOutput>(options),
            ElasticNetRegularization<T, TInput, TOutput> => new ElasticNetRegularization<T, TInput, TOutput>(options),
            _ => null,
        };
    }
}
