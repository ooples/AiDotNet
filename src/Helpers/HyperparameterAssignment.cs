using System.Globalization;
using System.Reflection;
using AiDotNet.LearningRateSchedulers;

namespace AiDotNet.Helpers;

/// <summary>
/// Matches the names in a hyperparameter search space to the options of the model and of its optimizer, and sets
/// them. Every name must match exactly one option and every value must convert, or this throws.
/// </summary>
internal sealed class HyperparameterAssignment
{
    private const string ModelPrefix = "model.";
    private const string OptimizerPrefix = "optimizer.";

    // Names the multi-fidelity and population searches add to every trial themselves. They are not options.
    private static readonly HashSet<string> SearchOwnNames =
        new(StringComparer.Ordinal) { "resource", "step", "member_id", "generation", "source_member_id" };

    // Short and alternative names, tried in order when no option has the given name itself.
    private static readonly Dictionary<string, string[]> Aliases = new(StringComparer.Ordinal)
    {
        ["lr"] = new[] { "learningrate", "initiallearningrate" },
        ["learningrate"] = new[] { "initiallearningrate" },
        ["initiallearningrate"] = new[] { "learningrate" },
        ["iterations"] = new[] { "maxiterations" },
        ["epochs"] = new[] { "maxepochs", "maxiterations" },
        ["maxepochs"] = new[] { "epochs", "maxiterations" },
        ["tol"] = new[] { "tolerance" },
        ["convergencetolerance"] = new[] { "tolerance" },
        ["patience"] = new[] { "earlystoppingpatience" },
        ["b1"] = new[] { "beta1" },
        ["b2"] = new[] { "beta2" },
        ["eps"] = new[] { "epsilon" },
        ["momentum"] = new[] { "initialmomentum" },
        ["lrdecay"] = new[] { "learningratedecay" },
        ["decay"] = new[] { "learningratedecay" },
        ["minlr"] = new[] { "minlearningrate" },
        ["maxlr"] = new[] { "maxlearningrate" },
        ["l2regularization"] = new[] { "regularizationstrength" },
        ["weightdecay"] = new[] { "regularizationstrength" },
        ["regularization"] = new[] { "regularizationstrength" },
        ["batch"] = new[] { "batchsize" },
        ["clipnorm"] = new[] { "maxgradientnorm" },
        ["gradientclipnorm"] = new[] { "maxgradientnorm" },
        ["clipvalue"] = new[] { "maxgradientvalue" },
        ["gradientclipvalue"] = new[] { "maxgradientvalue" },
    };

    private readonly Dictionary<string, Target> _targets = new(StringComparer.Ordinal);

    // Names of the search space that set no option of this model.
    private readonly HashSet<string> _unused = new(StringComparer.Ordinal);

    private readonly struct Target
    {
        public Target(bool isModel, string property)
        {
            IsModel = isModel;
            Property = property;
        }

        public bool IsModel { get; }

        public string Property { get; }
    }

    /// <summary>Matches every name in the search space and checks that its values convert.</summary>
    /// <param name="searchSpace">The names and the values each may take.</param>
    /// <param name="modelOptions">The model's options, or <c>null</c> when it has none.</param>
    /// <param name="optimizerOptions">The optimizer's options, or <c>null</c> when no optimizer trains the model.</param>
    /// <exception cref="ArgumentException">A name matches nothing or two options, or a value does not convert.</exception>
    public HyperparameterAssignment(HyperparameterSearchSpace searchSpace, object? modelOptions, object? optimizerOptions)
        : this(searchSpace, modelOptions, optimizerOptions, belongsToFactory: null, unmatched: null)
    {
    }

    /// <summary>Matches the names a model factory does not read to the options of the model it built.</summary>
    /// <param name="searchSpace">The names and the values each may take.</param>
    /// <param name="modelOptions">The model's options, or <c>null</c> when it has none.</param>
    /// <param name="optimizerOptions">The optimizer's options, or <c>null</c> when no optimizer trains the model.</param>
    /// <param name="belongsToFactory">Whether the factory uses a name itself. Such a name sets no option.</param>
    /// <param name="unmatched">Told each name that matches no option of this model, which another model the factory
    /// builds may have; <c>null</c> to throw for it.</param>
    public HyperparameterAssignment(
        HyperparameterSearchSpace searchSpace, object? modelOptions, object? optimizerOptions,
        Func<string, bool>? belongsToFactory, Action<string, ArgumentException>? unmatched)
    {
        var claimed = new Dictionary<(bool, string), string>();
        foreach (var parameter in searchSpace.Parameters)
        {
            if (belongsToFactory?.Invoke(parameter.Key) == true)
            {
                _unused.Add(parameter.Key);
                continue;
            }

            if (Match(parameter.Key, modelOptions, optimizerOptions) is not { } target)
            {
                var unknown = Unknown(parameter.Key, modelOptions, optimizerOptions);
                if (unmatched is null) throw unknown;
                unmatched(parameter.Key, unknown);
                _unused.Add(parameter.Key);
                continue;
            }

            if (claimed.TryGetValue((target.IsModel, target.Property), out string? other))
            {
                throw new ArgumentException(
                    $"'{other}' and '{parameter.Key}' in the search space both set {Describe(target)}. Remove one.",
                    nameof(searchSpace));
            }

            claimed[(target.IsModel, target.Property)] = parameter.Key;
            _targets[parameter.Key] = target;
            var options = (target.IsModel ? modelOptions : optimizerOptions)
                ?? throw new InvalidOperationException($"'{parameter.Key}' matched options that do not exist.");
            CheckValues(parameter.Key, parameter.Value, FindProperty(options, target.Property));
        }
    }

    /// <summary>Whether any name sets an option of the model.</summary>
    public bool ChangesModel => _targets.Values.Any(t => t.IsModel);

    /// <summary>Whether any name sets an option of the optimizer.</summary>
    public bool ChangesOptimizer => _targets.Values.Any(t => !t.IsModel);

    /// <summary>The names that set an option of the model.</summary>
    public IEnumerable<string> ModelNames => _targets.Where(target => target.Value.IsModel).Select(target => target.Key);

    /// <summary>The name that sets an option of the optimizer, or null when none does.</summary>
    public string? NameOfOptimizerOption(string property)
        => _targets.Where(target => !target.Value.IsModel && target.Value.Property == property)
            .Select(target => target.Key).FirstOrDefault();

    /// <summary>Sets one trial's values on the model's options.</summary>
    public void ApplyToModel(object options, IReadOnlyDictionary<string, object> values) => Apply(true, options, values);

    /// <summary>Sets one trial's values on the optimizer's options.</summary>
    public void ApplyToOptimizer(object options, IReadOnlyDictionary<string, object> values)
        => Apply(false, options, values);

    /// <summary>Checks that a rebuilt model has the option values it was rebuilt from.</summary>
    /// <exception cref="InvalidOperationException">The model did not carry an option over.</exception>
    public void RequireCarriedOver(object expected, object? actual, string modelName)
    {
        foreach (var target in _targets.Values.Where(t => t.IsModel))
        {
            object? wanted = FindProperty(expected, target.Property).GetValue(expected);
            object? kept = actual is null ? null : FindProperty(actual, target.Property).GetValue(actual);
            if (!Equals(wanted, kept))
            {
                throw new InvalidOperationException(
                    $"{modelName} did not keep {target.Property} = {wanted}, so a search over it would compare equal " +
                    "models. Remove it from the search space.");
            }
        }
    }

    private void Apply(bool toModel, object options, IReadOnlyDictionary<string, object> values)
    {
        foreach (var value in values)
        {
            if (!_targets.TryGetValue(value.Key, out var target))
            {
                if (_unused.Contains(value.Key) || SearchOwnNames.Contains(value.Key)) continue;
                throw new ArgumentException($"'{value.Key}' is not in the search space.", nameof(values));
            }

            if (target.IsModel != toModel) continue;
            var property = FindProperty(options, target.Property);
            object converted = ConvertValue(value.Key, value.Value, property);
            try
            {
                property.SetValue(options, converted);
            }
            catch (TargetInvocationException ex) when (ex.InnerException is { } reason)
            {
                throw new ArgumentException(
                    $"{Describe(target)} rejected {value.Value} for '{value.Key}': {reason.Message}", nameof(values), reason);
            }

            if (!toModel && target.Property == "InitialLearningRate") RebaseSchedule(options, value.Key);
        }
    }

    /// <summary>
    /// Gives the options a copy of their learning rate schedule that starts from the new rate. A schedule holds the
    /// rate it was built with, and that rate is the one the optimizer uses.
    /// </summary>
    private static void RebaseSchedule(object options, string name)
    {
        var holder = options.GetType().GetProperty("LearningRateScheduler", BindingFlags.Public | BindingFlags.Instance);
        if (holder?.GetValue(options) is not { } schedule) return;

        double rate = Convert.ToDouble(FindProperty(options, "InitialLearningRate").GetValue(options), CultureInfo.InvariantCulture);
        var rebased = (schedule as LearningRateSchedulerBase)?.WithBaseLearningRate(rate)
            ?? throw new NotSupportedException(
                $"'{name}' cannot be searched: {schedule.GetType().Name} sets the learning rates itself and does not use " +
                "the optimizer's. Remove the learning rate from the search space or the schedule from the optimizer.");
        holder.SetValue(options, rebased);
    }

    private static Target? Match(string name, object? modelOptions, object? optimizerOptions)
    {
        if (name.StartsWith(ModelPrefix, StringComparison.OrdinalIgnoreCase))
        {
            return FindName(modelOptions, name.Substring(ModelPrefix.Length)) is { } property
                ? new Target(true, property)
                : null;
        }

        if (name.StartsWith(OptimizerPrefix, StringComparison.OrdinalIgnoreCase))
        {
            return FindName(optimizerOptions, name.Substring(OptimizerPrefix.Length)) is { } property
                ? new Target(false, property)
                : null;
        }

        string? onModel = FindName(modelOptions, name);
        string? onOptimizer = FindName(optimizerOptions, name);
        if (onModel is not null && onOptimizer is not null)
        {
            throw new ArgumentException(
                $"'{name}' is an option of both the model and the optimizer. Write '{ModelPrefix}{onModel}' or " +
                $"'{OptimizerPrefix}{onOptimizer}'.");
        }

        if (onModel is not null) return new Target(true, onModel);
        return onOptimizer is null ? null : new Target(false, onOptimizer);
    }

    private static ArgumentException Unknown(string name, object? modelOptions, object? optimizerOptions)
    {
        string model = modelOptions is null
            ? "The model has no options to search."
            : $"Model options: {string.Join(", ", Searchable(modelOptions).Select(p => ModelPrefix + p))}.";
        string optimizer = optimizerOptions is null
            ? "The model trains itself, so there are no optimizer options."
            : $"Optimizer options: {string.Join(", ", Searchable(optimizerOptions).Select(p => OptimizerPrefix + p))}.";
        return new ArgumentException(
            $"'{name}' in the hyperparameter search space matches no option. {model} {optimizer}");
    }

    private static string? FindName(object? options, string name)
    {
        if (options is null) return null;
        string wanted = Normalize(name);
        var properties = Settable(options).Select(p => p.Name).Distinct(StringComparer.Ordinal).ToList();
        string? found = properties.FirstOrDefault(p => Normalize(p) == wanted);
        if (found is not null || !Aliases.TryGetValue(wanted, out string[]? aliases)) return found;
        return aliases.Select(alias => properties.FirstOrDefault(p => Normalize(p) == alias))
            .FirstOrDefault(p => p is not null);
    }

    private static string Normalize(string name)
        => name.Replace("_", string.Empty).Replace("-", string.Empty).ToLowerInvariant();

    private static IEnumerable<PropertyInfo> Settable(object options)
        => options.GetType().GetProperties(BindingFlags.Public | BindingFlags.Instance)
            .Where(p => p.CanRead && p.GetSetMethod() is not null && p.GetIndexParameters().Length == 0);

    private static IEnumerable<string> Searchable(object options)
        => Settable(options).Where(p => IsSimple(p.PropertyType)).Select(p => p.Name)
            .Distinct(StringComparer.Ordinal).OrderBy(p => p, StringComparer.Ordinal);

    private static bool IsSimple(Type type)
    {
        var plain = Nullable.GetUnderlyingType(type) ?? type;
        return plain.IsPrimitive || plain.IsEnum || plain == typeof(string) || plain == typeof(decimal);
    }

    /// <summary>The property as the most derived class declares it, so a hidden base property is not picked.</summary>
    private static PropertyInfo FindProperty(object options, string name)
        => Settable(options).Where(p => p.Name == name)
            .OrderByDescending(p => Depth(p.DeclaringType)).FirstOrDefault()
            ?? throw new InvalidOperationException($"{options.GetType().Name} has no settable {name}.");

    private static int Depth(Type? type)
    {
        int depth = 0;
        for (var current = type; current is not null; current = current.BaseType) depth++;
        return depth;
    }

    private static string Describe(Target target) => (target.IsModel ? ModelPrefix : OptimizerPrefix) + target.Property;

    private static void CheckValues(string name, ParameterDistribution distribution, PropertyInfo property)
    {
        switch (distribution)
        {
            case CategoricalDistribution categorical:
                foreach (object choice in categorical.Choices) ConvertValue(name, choice, property);
                break;
            case ContinuousDistribution continuous:
                var type = Nullable.GetUnderlyingType(property.PropertyType) ?? property.PropertyType;
                if (IsInteger(type))
                {
                    throw new ArgumentException(
                        $"'{name}' takes whole numbers, but the search space gives it a continuous range. Use " +
                        $"{nameof(HyperparameterSearchSpace.AddInteger)}.");
                }

                ConvertValue(name, continuous.Min, property);
                ConvertValue(name, continuous.Max, property);
                break;
            case IntegerDistribution integer:
                ConvertValue(name, integer.Min, property);
                ConvertValue(name, integer.Max, property);
                break;
        }
    }

    private static bool IsInteger(Type type)
        => type == typeof(int) || type == typeof(long) || type == typeof(short) || type == typeof(byte)
            || type == typeof(uint) || type == typeof(ulong) || type == typeof(ushort) || type == typeof(sbyte);

    private static object ConvertValue(string name, object? value, PropertyInfo property)
        => ConvertValue(name, value, property.PropertyType, property.Name);

    /// <summary>Converts a search space value without changing it, or throws.</summary>
    /// <param name="name">The name in the search space.</param>
    /// <param name="value">The value.</param>
    /// <param name="wanted">The type to convert to.</param>
    /// <param name="reader">What reads the value, for the error message.</param>
    internal static object ConvertValue(string name, object? value, Type wanted, string reader)
    {
        var type = Nullable.GetUnderlyingType(wanted) ?? wanted;
        if (value is not null)
        {
            if (type.IsInstanceOfType(value)) return value;
            try
            {
                if (TryConvert(value, type, out object? converted) && converted is not null) return converted;
            }
            catch (Exception ex) when (ex is FormatException or InvalidCastException or OverflowException or ArgumentException)
            {
                throw Inconvertible(ex);
            }
        }

        throw Inconvertible(null);

        ArgumentException Inconvertible(Exception? reason)
        {
            string allowed = type.IsEnum ? $" It takes {string.Join(", ", Enum.GetNames(type))}." : string.Empty;
            return new ArgumentException(
                $"'{name}' cannot take {value ?? "null"}: {reader} takes a {type.Name}.{allowed}", reason);
        }
    }

    private static bool TryConvert(object value, Type type, out object? converted)
    {
        converted = null;
        if (type.IsEnum)
        {
            converted = value is string text
                ? Enum.Parse(type, text, ignoreCase: true)
                : Enum.ToObject(type, Convert.ToInt64(value, CultureInfo.InvariantCulture));
            return Enum.IsDefined(type, converted);
        }

        // Yes and no, but not an arbitrary number.
        if (type == typeof(bool))
        {
            if (value is string flag) converted = bool.Parse(flag);
            else if (value is int number && number is 0 or 1) converted = number == 1;
            return converted is not null;
        }

        if (value is bool || !(type.IsPrimitive || type == typeof(string) || type == typeof(decimal))) return false;

        // Rounding 0.4 to 0 would search a different value than the one reported.
        if (IsInteger(type) && value is double or float or decimal)
        {
            double exact = Convert.ToDouble(value, CultureInfo.InvariantCulture);
            if (Math.Floor(exact) != exact) return false;
        }

        converted = Convert.ChangeType(value, type, CultureInfo.InvariantCulture);
        return true;
    }
}
