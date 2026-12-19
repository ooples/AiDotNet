using System.Reflection;
using AiDotNet.Models.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

public class OptimizerOptionsCopyTests
{
    [Fact]
    public void ASGDCopyConstructor_CopiesEverySettablePropertyAndRejectsNull()
    {
        var source = Populate(new ASGDOptimizerOptions<double, Matrix<double>, Vector<double>>(), out var unmutated);

        AssertCompleteCopy(source, new ASGDOptimizerOptions<double, Matrix<double>, Vector<double>>(source), unmutated);
        Assert.Throws<ArgumentNullException>(() =>
            new ASGDOptimizerOptions<double, Matrix<double>, Vector<double>>(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Models.Options.ASGDOptimizerOptions<double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>>()));
    }

    [Fact]
    public void RAdamCopyConstructor_CopiesEverySettablePropertyAndRejectsNull()
    {
        var source = Populate(new RAdamOptimizerOptions<double, Matrix<double>, Vector<double>>(), out var unmutated);

        AssertCompleteCopy(source, new RAdamOptimizerOptions<double, Matrix<double>, Vector<double>>(source), unmutated);
        Assert.Throws<ArgumentNullException>(() =>
            new RAdamOptimizerOptions<double, Matrix<double>, Vector<double>>(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Models.Options.RAdamOptimizerOptions<double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>>()));
    }

    [Fact]
    public void RpropCopyConstructor_CopiesEverySettablePropertyAndRejectsNull()
    {
        var source = Populate(new RpropOptimizerOptions<double, Matrix<double>, Vector<double>>(), out var unmutated);

        AssertCompleteCopy(source, new RpropOptimizerOptions<double, Matrix<double>, Vector<double>>(source), unmutated);
        Assert.Throws<ArgumentNullException>(() =>
            new RpropOptimizerOptions<double, Matrix<double>, Vector<double>>(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Models.Options.RpropOptimizerOptions<double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>>()));
    }

    /// <summary>
    /// Gives every settable property a value distinguishable from its default, and reports the ones it
    /// could not.
    /// </summary>
    /// <remarks>
    /// The reporting is the point. An earlier version fell back to writing the CURRENT value back for any
    /// type it did not handle, which silently removed those properties from the test: a reference property
    /// defaulting to <c>null</c> — <c>DataSampler</c> and <c>LearningRateScheduler</c> both do — stayed
    /// null on both sides, so <c>Assert.Equal(null, null)</c> passed whether or not the copy constructor
    /// touched it. The test claimed to check every settable property while quietly checking a subset.
    /// </remarks>
    [Fact]
    public void BFGSCopyConstructor_CopiesEverySettablePropertyAndRejectsNull()
    {
        var source = Populate(new BFGSOptimizerOptions<double, Matrix<double>, Vector<double>>(), out var unmutated);

        AssertCompleteCopy(source, new BFGSOptimizerOptions<double, Matrix<double>, Vector<double>>(source), unmutated);
        Assert.Throws<ArgumentNullException>(() =>
            new BFGSOptimizerOptions<double, Matrix<double>, Vector<double>>(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Models.Options.BFGSOptimizerOptions<double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>>()));
    }

    [Fact]
    public void LBFGSCopyConstructor_CopiesEverySettablePropertyAndRejectsNull()
    {
        var source = Populate(new LBFGSOptimizerOptions<double, Matrix<double>, Vector<double>>(), out var unmutated);

        AssertCompleteCopy(source, new LBFGSOptimizerOptions<double, Matrix<double>, Vector<double>>(source), unmutated);
        Assert.Throws<ArgumentNullException>(() =>
            new LBFGSOptimizerOptions<double, Matrix<double>, Vector<double>>(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Models.Options.LBFGSOptimizerOptions<double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>>()));
    }

    [Fact]
    public void TrustRegionCopyConstructor_CopiesEverySettablePropertyAndRejectsNull()
    {
        var source = Populate(new TrustRegionOptimizerOptions<double, Matrix<double>, Vector<double>>(), out var unmutated);

        AssertCompleteCopy(source, new TrustRegionOptimizerOptions<double, Matrix<double>, Vector<double>>(source), unmutated);
        Assert.Throws<ArgumentNullException>(() =>
            new TrustRegionOptimizerOptions<double, Matrix<double>, Vector<double>>(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Models.Options.TrustRegionOptimizerOptions<double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>>()));
    }

    private static TOptions Populate<TOptions>(TOptions options, out List<string> unmutated)
    {
        var skipped = new List<string>();
        foreach (var property in WritableProperties(typeof(TOptions)))
        {
            object? current = property.GetValue(options);
            object? value = property.PropertyType switch
            {
                // Derived from the current value rather than a literal, so a property whose default
                // happens to equal the literal cannot silently drop out of the sweep. Rprop's
                // InitialLearningRate defaults to exactly the 0.25 an earlier version used.
                Type type when type == typeof(bool) => !(bool)(current ?? throw new InvalidOperationException("current is null where it is required.")),
                Type type when type == typeof(bool?) => !(current as bool? ?? false),
                Type type when type == typeof(int) => (int)(current ?? throw new InvalidOperationException("current is null where it is required.")) + 17,
                Type type when type == typeof(int?) => (current as int? ?? 0) + 19,
                Type type when type == typeof(long) => (long)(current ?? throw new InvalidOperationException("current is null where it is required.")) + 23L,
                Type type when type == typeof(double) => (double)(current ?? throw new InvalidOperationException("current is null where it is required.")) + 1.5,
                Type type when type == typeof(double?) => (current as double? ?? 0.0) + 1.75,
                Type type when type == typeof(float) => (float)(current ?? throw new InvalidOperationException("current is null where it is required.")) + 1.25f,
                Type type when type == typeof(string) => (current as string ?? "") + "copy-test-sentinel",
                Type type when type == typeof(AiDotNet.Models.Options.VarianceReductionOptions)
                    => new AiDotNet.Models.Options.VarianceReductionOptions { StartEpoch = 3, RefreshEveryEpochs = 2 },
                // FirstOrDefault, not First: a single-member enum (or one whose only member already equals
                // the current value) would otherwise throw out of the helper and read as a crash rather
                // than as this property being uncoverable.
                Type type when type.IsEnum => Enum.GetValues(type).Cast<object>()
                    .FirstOrDefault(candidate => !Equals(candidate, current)),
                _ => null,
            };

            if (value is null || Equals(value, current))
            {
                // A reference property that defaults to a FRESH instance is still covered: source and a
                // default-constructed copy hold different instances, so the reference-equality assertion
                // fails if the copy constructor skipped it. Only a property that is null on both sides
                // proves nothing, and those are the real holes.
                if (current is null)
                {
                    skipped.Add($"{property.Name} ({property.PropertyType.Name})");
                }
                continue;
            }

            if (TrySet(options, property, value))
            {
                continue;
            }

            // The sweep offsets a value rather than picking a literal, which walks a range-validated
            // property straight out of its range: ArmijoConstant must be strictly inside (0, 1) and the
            // swept 1.5001 is not. Rejecting it is the setter working. Retry inside the range instead of
            // letting the property drop out of the sweep, which would quietly stop verifying its copy.
            var accepted = false;
            foreach (var candidate in InRangeCandidates(property.PropertyType, current))
            {
                if (Equals(candidate, current)) continue;
                if (TrySet(options, property, candidate)) { accepted = true; break; }
            }

            if (!accepted)
            {
                skipped.Add($"{property.Name} ({property.PropertyType.Name})");
            }
        }

        unmutated = skipped;
        return options;
    }

    /// <summary>Assigns a property, reporting a validating setter's rejection rather than throwing.</summary>
    private static bool TrySet(object? target, PropertyInfo property, object? value)
    {
        try
        {
            property.SetValue(target, value);
            return true;
        }
        catch (TargetInvocationException exception) when (exception.InnerException is ArgumentException)
        {
            return false;
        }
        catch (ArgumentException)
        {
            return false;
        }
    }

    /// <summary>
    /// Values to try when a validating setter rejects the swept one.
    /// </summary>
    /// <remarks>
    /// Every range-validated option in this hierarchy is a fraction, a probability, or a small positive
    /// count, so halving the current value clears the upper bound while staying positive, and the fixed
    /// fractions cover a property whose current value is zero.
    /// </remarks>
    private static IEnumerable<object> InRangeCandidates(Type type, object? current)
    {
        if (type == typeof(double) || type == typeof(double?))
        {
            double value = current as double? ?? 0.0;
            yield return value / 2.0;
            yield return (value + 1.0) / 2.0;
            yield return 0.5;
            yield return 0.25;
            yield return 0.125;
        }
        else if (type == typeof(float) || type == typeof(float?))
        {
            float value = current as float? ?? 0f;
            yield return value / 2f;
            yield return 0.5f;
            yield return 0.25f;
        }
        else if (type == typeof(int) || type == typeof(int?))
        {
            int value = current as int? ?? 0;
            yield return value + 1;
            yield return Math.Max(1, value - 1);
        }
    }

    /// <summary>
    /// Properties that are null by default and whose types this helper cannot instantiate, so a copy of
    /// them cannot be distinguished from an omission.
    /// </summary>
    /// <remarks>
    /// Kept explicit so a NEW uncoverable property fails the test rather than joining a silent hole. Both
    /// entries are interfaces with no in-repo test double reachable from here; every other collaborator
    /// defaults to a fresh instance and is therefore covered by reference identity.
    /// </remarks>
    private static readonly HashSet<string> KnownUncoverableProperties = new HashSet<string>
    {
        "LearningRateScheduler (ILearningRateScheduler)",
        "DataSampler (IDataSampler)",
    };

    private static void AssertCompleteCopy<TOptions>(TOptions source, TOptions copy, List<string> unmutated)
    {
        Assert.NotSame(source, copy);
        foreach (var property in WritableProperties(typeof(TOptions)))
        {
            object? sourceValue = property.GetValue(source);
            object? copyValue = property.GetValue(copy);
            if (sourceValue is not null && DeepCopiedProperties.Contains(property.Name))
            {
                // A deep-copied nested options object: the copy must own a separate instance (mutating it must not
                // reach the source) that carries every setting.
                Assert.True(copyValue is not null && !ReferenceEquals(sourceValue, copyValue),
                    $"{typeof(TOptions).Name}.{property.Name} was not deep-copied: the copy shares the source's instance.");
                foreach (var nested in WritableProperties(property.PropertyType))
                {
                    Assert.True(Equals(nested.GetValue(sourceValue), nested.GetValue(copyValue)),
                        $"{typeof(TOptions).Name}.{property.Name}.{nested.Name} was not copied: source has " +
                        $"{nested.GetValue(sourceValue) ?? "null"}, copy has {nested.GetValue(copyValue) ?? "null"}.");
                }
                continue;
            }

            Assert.True(Equals(sourceValue, copyValue),
                $"{typeof(TOptions).Name}.{property.Name} was not copied: source has " +
                $"{sourceValue ?? "null"}, copy has {copyValue ?? "null"}.");
        }

        var unexpected = unmutated.Where(name => !KnownUncoverableProperties.Contains(name)).ToList();
        Assert.True(unexpected.Count == 0,
            $"{typeof(TOptions).Name} has settable properties this test could not distinguish from their " +
            $"defaults, so the copy is unverified for them: {string.Join(", ", unexpected)}. Add a case to " +
            "Populate for the type, or add the property to KnownUncoverableProperties with a reason.");
    }

    /// <summary>
    /// Nested options objects the copy constructors deep-copy, so the copy can be changed without changing the
    /// source. Every other reference-typed option is shared and verified by reference identity.
    /// </summary>
    private static readonly HashSet<string> DeepCopiedProperties = new HashSet<string>
    {
        nameof(GradientBasedOptimizerOptions<double, double[], double>.VarianceReduction),
    };

    private static IEnumerable<PropertyInfo> WritableProperties(Type type)
        => type.GetProperties(BindingFlags.Instance | BindingFlags.Public)
            .Where(property => property.CanRead && property.CanWrite && property.GetIndexParameters().Length == 0);
}
