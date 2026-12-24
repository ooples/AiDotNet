using System;
using System.Linq;
using System.Reflection;

namespace AiDotNet.Models;

public static partial class CloneEngine
{
    /// <summary>
    /// The constructor that would create an instance like <paramref name="source"/>, and the values the instance holds for
    /// its parameters; <see cref="Type.Missing"/> where it holds none and the parameter's default applies.
    /// </summary>
    /// <returns><c>null</c> when the clone plan has no constructor that fits this instance.</returns>
    internal static (ConstructorInfo Constructor, object?[] Arguments)? ReadConstructorArguments(object source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));

        var type = source.GetType();
        var plan = CloneRegistry.GetPlan(type);
        foreach (var candidate in plan.ConstructorBindings)
        {
            var arguments = new object?[candidate.Count];
            bool available = true;
            for (int i = 0; i < arguments.Length && available; i++)
            {
                if (candidate[i].Kind == CloneConstructorArgumentKind.ParameterDefault) arguments[i] = Type.Missing;
                else available = TryReadBoundMember(candidate[i], source, out arguments[i]);
            }

            if (!available) continue;
            var constructors = type.GetConstructors(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance)
                .Where(constructor => MatchesBoundConstructor(constructor, candidate, arguments)).ToArray();
            if (constructors.Length == 1) return (constructors[0], arguments);
        }

        if (plan.ConstructorBindings.Count > 0) return null;

        foreach (var candidate in plan.ConstructorCandidates)
        {
            var arguments = new object?[candidate.Count];
            bool available = true;
            for (int i = 0; i < arguments.Length && available; i++)
            {
                if (candidate[i] == UseDefault) arguments[i] = Type.Missing;
                else available = TryReadMember(type, candidate[i], source, out arguments[i]);
            }

            if (available && MatchConstructor(type, candidate, arguments) is { } constructor) return (constructor, arguments);
        }

        return null;
    }
}
