using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>Searches the bytes of a saved network for the values it was trained on.</summary>
/// <remarks>
/// Consecutive values are recognized as double, float, or 32-bit or 64-bit integers. Values that a network scaled are
/// recognized only when it scales them in one of its own preprocessing methods. Statistics of the values, such as a
/// running mean, are not examples and are not searched for.
/// </remarks>
internal static class SavedTrainingExamples
{
    internal enum Finding
    {
        NotFound,
        Found,

        /// <summary>The values are too few or too uniform for a match, or the lack of one, to mean anything.</summary>
        CannotJudge
    }

    private const int ShortestRun = 4;
    private const int LongestRun = 8;
    private const int MostRuns = 16;

    /// <summary>
    /// Fails when the file has training values and there is no reason for it, when there is a reason but no values, and
    /// when the input does not allow a decision, unless the clone test explicitly allows a short input.
    /// </summary>
    internal static void Check<T>(
        string network, byte[] file, Tensor<T> input, Tensor<T> target, IReadOnlyList<Tensor<T>> preprocessed, string? reason,
        bool allowShortInput = false)
    {
        var ofInput = Search(file, input);
        bool shortCloneProbe = allowShortInput && input.Length < ShortestRun;
        Assert.True(shortCloneProbe || ofInput != Finding.CannotJudge,
            $"{network}: can't judge whether the saved network contains its training input, use a varied input.");

        var ofTarget = Search(file, target);
        if (ofTarget == Finding.CannotJudge)
        {
            // Common: a class label or a single output has too few values.
            Console.WriteLine($"{network}: only the training input was searched for, the target has too few or too uniform values.");
        }

        bool scaled = preprocessed.Any(values => Search(file, values) == Finding.Found);
        bool found = ofInput == Finding.Found || ofTarget == Finding.Found || scaled;
        // A short clone input cannot identify a saved example on its own. Still check long
        // targets and preprocessed values before letting the clone comparison continue.
        if (shortCloneProbe && !found)
        {
            Console.WriteLine($"{network}: training input too short to identify. Continuing with the clone comparison.");
            return;
        }

        if (reason is null)
        {
            string what = ofInput == Finding.Found ? "input" : scaled ? "preprocessed input" : "target";
            Assert.False(found, $"{network} saves values of its training {what}. Mark the field with [Scratch] or " +
                "[TrainingRows], or say in SavesTrainingExamplesBecause why it must be saved.");
        }
        else
        {
            Assert.True(found, $"{network} does not save its training examples: remove SavesTrainingExamplesBecause ({reason}).");
        }
    }

    /// <summary>
    /// The input after each of the network's own preprocessing methods, such as <c>PreprocessImage</c> or
    /// <c>NormalizeFrames</c>. A method that refuses this input is passed over.
    /// </summary>
    internal static IReadOnlyList<Tensor<T>> Preprocessed<T>(object network, Tensor<T> input)
    {
        var results = new List<Tensor<T>>();
        var seen = new HashSet<string>();
        for (Type? type = network.GetType(); type is not null; type = type.BaseType)
        {
            foreach (var method in type.GetMethods(
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly))
            {
                var parameters = method.GetParameters();
                bool preprocesses = method.Name.StartsWith("Preprocess", StringComparison.Ordinal)
                    || method.Name.StartsWith("Normalize", StringComparison.Ordinal);
                if (!preprocesses || method.IsGenericMethodDefinition || method.ReturnType != typeof(Tensor<T>)
                    || parameters.Length != 1 || parameters[0].ParameterType != typeof(Tensor<T>) || !seen.Add(method.Name))
                {
                    continue;
                }

                try
                {
                    if (method.Invoke(network, new object[] { input }) is Tensor<T> values && !ReferenceEquals(values, input))
                    {
                        results.Add(values);
                    }
                }
                catch (TargetInvocationException)
                {
                    // Meant for something else than the network's input, such as a mask or raw audio.
                }
            }
        }

        return results;
    }

    internal static Finding Search<T>(byte[] file, Tensor<T> tensor)
    {
        double[] values = tensor.ToVector().ToArray().Select(value => Convert.ToDouble(value)).ToArray();
        int length = Math.Min(LongestRun, values.Length);
        if (length < ShortestRun) return Finding.CannotJudge;

        int tried = 0;
        for (int start = 0; start <= values.Length - ShortestRun && tried < MostRuns; start += length)
        {
            double[] run = values.Skip(start).Take(length).ToArray();
            if (!IsVaried(run)) continue;
            tried++;
            if (Encodings(run).Any(pattern => file.AsSpan().IndexOf(pattern) >= 0)) return Finding.Found;
        }

        return tried == 0 ? Finding.CannotJudge : Finding.NotFound;
    }

    // Constant values, and counts such as 0, 1, 2, 3, are in many files that hold no example.
    private static bool IsVaried(double[] run)
    {
        if (run.Any(value => double.IsNaN(value) || double.IsInfinity(value)) || run.Distinct().Count() < 3) return false;
        double step = run[1] - run[0];
        return Enumerable.Range(1, run.Length - 1).Any(i => run[i] - run[i - 1] != step);
    }

    private static IEnumerable<byte[]> Encodings(double[] run)
    {
        yield return run.SelectMany(BitConverter.GetBytes).ToArray();
        yield return run.SelectMany(value => BitConverter.GetBytes((float)value)).ToArray();
        if (run.All(value => value == Math.Floor(value) && Math.Abs(value) < int.MaxValue))
        {
            yield return run.SelectMany(value => BitConverter.GetBytes((int)value)).ToArray();
            yield return run.SelectMany(value => BitConverter.GetBytes((long)value)).ToArray();
        }
    }
}
