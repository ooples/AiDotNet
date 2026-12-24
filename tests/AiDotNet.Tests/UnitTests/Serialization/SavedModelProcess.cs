#if NET10_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Serialization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using AiDotNet.Tests.NeuralNetworks.Graph;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Tests.UnitTests.Serialization;

/// <summary>Loads saved models in a process of its own.</summary>
internal static class SavedModelProcess
{
    // The new process makes a test licence of its own. It has to use this process's one to open its encrypted files.
    private const string LicenseVariable = "AIDOTNET_TEST_PARENT_LICENSE";
    private const string PublicKeyVariable = "AIDOTNET_TEST_PARENT_PUBLIC_KEY";

    /// <summary>What a network answered after saving and loading, compared with before.</summary>
    internal sealed record Outcome(string Kind, string? Detail)
    {
        internal const string Same = "same", Different = "different", Refused = "refused", NotBuilt = "not built";
    }

    /// <summary>What the model takes: all rows in one matrix or tensor, or one vector per row.</summary>
    internal enum InputKind { Matrix, Tensor, Vector }

    /// <summary>Loads a file in a new process and returns its predictions for these rows, one after the other.</summary>
    internal static async Task<double[]> PredictAsync(string path, bool throughBuilder, InputKind input, double[][] rows)
        => await RunAsync<double[]>(TimeSpan.FromMinutes(4), "predict", path, throughBuilder ? "builder" : "result",
            input.ToString(), JsonSerializer.Serialize(rows));

    /// <summary>Builds, saves and loads a network in a new process.</summary>
    internal static async Task<Outcome> CheckAsync(Type network, TimeSpan timeout)
        => await RunAsync<Outcome>(timeout, "check", network.AssemblyQualifiedName ?? throw new ArgumentException("No name."));

    private static async Task<TResult> RunAsync<TResult>(TimeSpan timeout, params string[] arguments) where TResult : class
    {
        var command = new[] { "test-assembly", typeof(SavedModelProcess).Assembly.Location, typeof(SavedModelProcess).FullName ?? "" };
        var (status, error, json) = await ModelShapeConformanceProcess.RunWorkerAsync([.. command, .. arguments], timeout,
            new Dictionary<string, string?>
            {
                [LicenseVariable] = Environment.GetEnvironmentVariable("AIDOTNET_LICENSE_KEY"),
                [PublicKeyVariable] = Convert.ToBase64String(LicenseTestSupport.TestPublicKey)
            });
        return status is null && json is not null
            ? JsonSerializer.Deserialize<TResult>(json) ?? throw new InvalidOperationException("The process printed nothing.")
            : throw new InvalidOperationException($"{status}: {error}");
    }

    /// <summary>The new process starts here, after the test assembly's own set-up.</summary>
    internal static int Run(string[] args)
    {
        if (Environment.GetEnvironmentVariable(PublicKeyVariable) is { Length: > 0 } publicKey) UseParentLicense(publicKey);
        Console.WriteLine(args[0] == "check"
            ? JsonSerializer.Serialize(Check(Type.GetType(args[1], throwOnError: true) ?? throw new TypeLoadException(args[1])))
            : JsonSerializer.Serialize(Predict(args[1], args[2] == "builder", (InputKind)Enum.Parse(typeof(InputKind), args[3]), args[4])));
        return 0;
    }

    private static void UseParentLicense(string publicKey)
    {
        var keys = LicensePublicKeyProvider.CurrentSnapshot() is { } trusted
            ? trusted.ToDictionary(key => key.Key, key => key.Value, StringComparer.Ordinal)
            : new Dictionary<string, byte[]>(StringComparer.Ordinal);
        keys[LicenseTestSupport.TestKid] = Convert.FromBase64String(publicKey);
        LicensePublicKeyProvider.OverrideForTesting(keys);
        Environment.SetEnvironmentVariable("AIDOTNET_LICENSE_KEY", Environment.GetEnvironmentVariable(LicenseVariable));
    }

    private static double[] Predict(string path, bool throughBuilder, InputKind kind, string json)
    {
        var rows = JsonSerializer.Deserialize<double[][]>(json) ?? throw new ArgumentException("No input rows.");
        if (kind == InputKind.Vector)
        {
            var model = Load<Vector<double>, Vector<double>>(path, throughBuilder);
            return rows.SelectMany(row => model.Predict(new Vector<double>(row)).ToArray()).ToArray();
        }

        var matrix = new Matrix<double>(rows.Length, rows[0].Length);
        var tensor = new Tensor<double>(new[] { rows.Length, rows[0].Length });
        for (int i = 0; i < rows.Length; i++)
            for (int j = 0; j < rows[i].Length; j++) matrix[i, j] = tensor[i, j] = rows[i][j];
        return kind == InputKind.Tensor
            ? Load<Tensor<double>, Tensor<double>>(path, throughBuilder).Predict(tensor).ToArray()
            : Load<Matrix<double>, Vector<double>>(path, throughBuilder).Predict(matrix).ToArray();
    }

    private static AiModelResult<double, TInput, TOutput> Load<TInput, TOutput>(string path, bool throughBuilder)
    {
        if (throughBuilder) return new AiModelBuilder<double, TInput, TOutput>().LoadModel(path);
        var result = new AiModelResult<double, TInput, TOutput>();
        result.LoadFromFile(path);
        return result;
    }

    private static Outcome Check(Type type)
    {
        string? reason = null;
        foreach (bool changed in new[] { true, false })
        {
            foreach (var kind in new[] { InputType.ThreeDimensional, InputType.TwoDimensional, InputType.OneDimensional })
            {
                NeuralNetworkBase<double> network;
                Tensor<double> input;
                double[] expected;
                AiModelResult<double, Tensor<double>, Tensor<double>> result;
                try
                {
                    if (Build(type, kind, changed) is not { } built)
                        return new Outcome(Outcome.NotBuilt, "no public constructor takes only an architecture and optional arguments");
                    network = built;
                    int[] sample = network.Architecture.GetInputShape();
                    if (sample.Length == 0 || sample.Any(size => size <= 0)) continue;
                    input = new Tensor<double>(new[] { 1 }.Concat(sample).ToArray());
                    // Whole numbers are valid token ids as well as valid features.
                    for (int i = 0; i < input.Length; i++) input[i] = i * 7 % 13;
                    result = new AiModelResult<double, Tensor<double>, Tensor<double>> { Model = network };
                    result.OptimizationResult.BestSolution = network;
                    expected = result.Predict(input).ToArray();
                    if (!expected.SequenceEqual(result.Predict(input).ToArray()))
                    {
                        reason = "two predictions for the same input differ before saving";
                        continue;
                    }
                }
                catch (Exception ex)
                {
                    // This combination of input and options isn't one the network takes.
                    reason ??= Describe(ex);
                    continue;
                }

                return SaveAndLoad(network, result, input, expected);
            }
        }

        return new Outcome(Outcome.NotBuilt, reason ?? "no concrete input shape");
    }

    private static Outcome SaveAndLoad(NeuralNetworkBase<double> network,
        AiModelResult<double, Tensor<double>, Tensor<double>> result, Tensor<double> input, double[] expected)
    {
        string path = Path.Combine(Path.GetTempPath(), $"aidn-{Guid.NewGuid():N}.model");
        try
        {
            var arguments = ModelConstructorArguments.Save(network);
            result.SaveModel(path);
            var loaded = new AiModelBuilder<double, Tensor<double>, Tensor<double>>().LoadModel(path);
            var actual = loaded.Predict(input).ToArray();
            if (!expected.SequenceEqual(actual)) return new Outcome(Outcome.Different, "the predictions differ");
            return JToken.DeepEquals(arguments, ModelConstructorArguments.Save(loaded.Model ?? throw new InvalidOperationException("No model.")))
                ? new Outcome(Outcome.Same, null)
                : new Outcome(Outcome.Different, "the constructor arguments differ");
        }
        catch (Exception ex)
        {
            return new Outcome(Outcome.Refused, Describe(ex));
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static NeuralNetworkBase<double>? Build(Type type, InputType kind, bool changed)
    {
        var constructor = type.GetConstructors()
            .Where(candidate => candidate.GetParameters() is { Length: > 0 } parameters
                && parameters[0].ParameterType == typeof(NeuralNetworkArchitecture<double>)
                && parameters.Skip(1).All(parameter => parameter.HasDefaultValue))
            .OrderBy(candidate => candidate.GetParameters().Length)
            .ThenBy(candidate => candidate.ToString(), StringComparer.Ordinal)
            .FirstOrDefault();
        if (constructor is null) return null;

        var architecture = kind switch
        {
            InputType.OneDimensional => new NeuralNetworkArchitecture<double>(kind, NeuralNetworkTaskType.Regression, inputSize: 16, outputSize: 4),
            InputType.TwoDimensional => new NeuralNetworkArchitecture<double>(kind, NeuralNetworkTaskType.Regression, inputHeight: 16, inputWidth: 16, outputSize: 4),
            _ => new NeuralNetworkArchitecture<double>(kind, NeuralNetworkTaskType.Regression, inputDepth: 3, inputHeight: 32, inputWidth: 32, outputSize: 4)
        };
        var arguments = constructor.GetParameters().Select((parameter, i) => i == 0 ? architecture : Argument(parameter, changed)).ToArray();
        return (NeuralNetworkBase<double>)constructor.Invoke(arguments);
    }

    /// <summary>
    /// Options at their small test size where they have one. They also get values other than their defaults, or a network
    /// that comes back with default options would pass.
    /// </summary>
    private static object? Argument(ParameterInfo parameter, bool changed)
    {
        var type = parameter.ParameterType;
        var small = type.GetMethods(BindingFlags.Public | BindingFlags.Static).FirstOrDefault(method =>
            method.Name == "TinyForTests" && type.IsAssignableFrom(method.ReturnType)
            && method.GetParameters().All(option => option.HasDefaultValue));
        object? value = small?.Invoke(null, small.GetParameters().Select(option => option.DefaultValue).ToArray()) ?? parameter.DefaultValue;
        if (!changed || !typeof(ModelOptions).IsAssignableFrom(type) || type.IsAbstract) return value;

        value ??= type.GetConstructor(Type.EmptyTypes)?.Invoke(null);
        if (value is null) return null;
        foreach (var property in value.GetType().GetProperties().Where(property => property.PropertyType == typeof(double)
            && property.CanRead && property.SetMethod is { IsPublic: true } && property.GetIndexParameters().Length == 0))
        {
            if (property.GetValue(value) is double number && number > 0 && number < 1) property.SetValue(value, number * 0.9);
        }

        return value;
    }

    private static string Describe(Exception ex)
    {
        while (ex is TargetInvocationException { InnerException: { } inner }) ex = inner;
        return $"{ex.GetType().Name}: {ex.Message.Split('\n')[0].Trim()}";
    }
}
#endif
