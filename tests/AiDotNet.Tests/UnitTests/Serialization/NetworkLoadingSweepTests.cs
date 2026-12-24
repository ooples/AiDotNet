#if NET10_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.NeuralNetworks;
using AiDotNet.Serialization;
using AiDotNet.Tests.NeuralNetworks.Graph;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Serialization;

/// <summary>
/// Every network that can't be created without arguments is loaded through AiModelBuilder.LoadModel, without a factory,
/// and answers exactly as before.
/// </summary>
public class NetworkLoadingSweepTests
{
    private const int ShardCount = 8;
    private const int Workers = 2;

    /// <summary>
    /// Networks for which this test finds no input or options, so it says nothing about loading them, each with the
    /// reason. Take a network out when the test can build it.
    /// </summary>
    private static readonly Dictionary<string, string> CannotBeBuiltHere = new(StringComparer.Ordinal);

    private readonly ITestOutputHelper _output;

    public NetworkLoadingSweepTests(ITestOutputHelper output) => _output = output;

    /// <summary>All parts, or the one a CI job names.</summary>
    public static IEnumerable<object[]> Shards()
        => Environment.GetEnvironmentVariable("AIDOTNET_NETWORK_LOADING_SHARD") is { Length: > 0 } selected
            ? [[int.Parse(selected, System.Globalization.CultureInfo.InvariantCulture)]]
            : Enumerable.Range(0, ShardCount).Select(shard => new object[] { shard });

    [Trait("Category", "Sweep")]
    [SkippableTheory(Timeout = 1800000)]
    [MemberData(nameof(Shards))]
    public async Task LoadedNetwork_AnswersAsBefore(int shard)
    {
        Skip.IfNot(ModelShapeConformanceProcess.IsWorkerAvailable(out string? missing), missing);

        var networks = typeof(NeuralNetworkBase<>).Assembly.GetTypes()
            .Where(type => type is { IsClass: true, IsAbstract: false, IsGenericTypeDefinition: true, IsNested: false }
                && type.GetGenericArguments().Length == 1
                && ModelConstructorArguments.AppliesTo(type))
            .OrderBy(type => type.FullName, StringComparer.Ordinal)
            .Where((_, i) => i % ShardCount == shard)
            .Select(type => type.MakeGenericType(typeof(double)))
            .ToArray();

        using var free = new SemaphoreSlim(Workers);
        var outcomes = await Task.WhenAll(networks.Select(async network =>
        {
            await free.WaitAsync();
            try
            {
                return (Name: network.Name.Split('`')[0], Outcome: await SavedModelProcess.CheckAsync(network, TimeSpan.FromSeconds(120)));
            }
            catch (InvalidOperationException ex)
            {
                return (Name: network.Name.Split('`')[0], Outcome: new SavedModelProcess.Outcome("no result", ex.Message));
            }
            finally
            {
                free.Release();
            }
        }));

        _output.WriteLine($"Listed as impossible to build here, in all parts: {CannotBeBuiltHere.Count}");
        foreach (var kind in outcomes.GroupBy(outcome => outcome.Outcome.Kind))
        {
            _output.WriteLine($"{kind.Key}: {kind.Count()} of {outcomes.Length}");
            if (kind.Key == SavedModelProcess.Outcome.Same) continue;
            foreach (var (name, outcome) in kind) _output.WriteLine($"  {name}: {outcome.Detail}");
        }

        Assert.Contains(outcomes, outcome => outcome.Outcome.Kind == SavedModelProcess.Outcome.Same);
        var notBuilt = outcomes.Where(outcome => outcome.Outcome.Kind == SavedModelProcess.Outcome.NotBuilt)
            .Select(outcome => outcome.Name).OrderBy(name => name, StringComparer.Ordinal).ToArray();
        var listed = CannotBeBuiltHere.Keys.Intersect(outcomes.Select(outcome => outcome.Name))
            .OrderBy(name => name, StringComparer.Ordinal).ToArray();
        Assert.DoesNotContain(CannotBeBuiltHere, entry => string.IsNullOrWhiteSpace(entry.Value));
        Assert.True(listed.SequenceEqual(notBuilt),
            $"{notBuilt.Length} of {outcomes.Length} networks can't be built here, but {listed.Length} are listed. "
            + $"Not listed: {string.Join(", ", notBuilt.Except(listed))}. Listed, but built: {string.Join(", ", listed.Except(notBuilt))}.");
        Assert.Empty(outcomes.Where(outcome =>
            outcome.Outcome.Kind is not (SavedModelProcess.Outcome.Same or SavedModelProcess.Outcome.NotBuilt)));
    }
}
#endif
