using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace AiDotNet.TestImpact.TypeImpact;

/// <summary>
/// Deterministically assigns test classes not covered by any manual shard filter into balanced
/// auto-generated shards so new test classes land in exactly one shard without manual hardcoding.
/// </summary>
internal static class ShardAssignmentGenerator
{
    private static readonly Regex ExcludedCategory = new(@"Category\s*!=\s*([^&|()\s]+)", RegexOptions.None, TimeSpan.FromSeconds(1));

    public static int Run(AssemblyIndex index, Options options)
    {
        var manifest = JsonNode.Parse(File.ReadAllText(options.Shards))?.AsArray()
            ?? throw new InvalidDataException($"{options.Shards} is not a JSON array of shards");

        var outputShards = new JsonArray();
        var generatedShards = new JsonArray();
        int totalAssigned = 0;

        // Preserve all existing non-auto shards verbatim so regeneration is idempotent.
        foreach (var shard in manifest)
        {
            if (shard is null)
            {
                continue;
            }

            var name = (string?)shard["name"] ?? string.Empty;
            if (!name.StartsWith(options.AutoShardPrefix, StringComparison.Ordinal))
            {
                outputShards.Add(shard.DeepClone());
            }
        }

        foreach (var (project, assembly) in options.Projects.OrderBy(p => p.Key, StringComparer.Ordinal))
        {
            var manualFilters = new List<VsTestFilter>();
            var deliberate = new SortedSet<string>(options.ExcludedCategories, StringComparer.OrdinalIgnoreCase);
            var manifestExcluded = new SortedSet<string>(StringComparer.OrdinalIgnoreCase);
            bool unfiltered = false;
            string framework = "net10.0";

            foreach (var shard in manifest)
            {
                if (shard is null || (string?)shard["project"] != project)
                {
                    continue;
                }

                var shardName = (string?)shard["name"] ?? string.Empty;
                if (shardName.StartsWith(options.AutoShardPrefix, StringComparison.Ordinal))
                {
                    continue;
                }

                if ((string?)shard["framework"] is { Length: > 0 } fw)
                {
                    framework = fw;
                }

                var text = (string?)shard["filter"] ?? string.Empty;
                if (text.Length == 0)
                {
                    unfiltered = true;
                    continue;
                }

                manualFilters.Add(VsTestFilter.Parse(text));
                foreach (Match match in ExcludedCategory.Matches(text))
                {
                    var cat = match.Groups[1].Value;
                    deliberate.Add(cat);
                    manifestExcluded.Add(cat);
                }
            }

            if (unfiltered)
            {
                continue;
            }

            var classes = index.Nodes
                .SelectMany(n => n.TestClasses)
                .Where(c => c.Node.Assembly == assembly)
                .OrderBy(c => c.VsTestName, StringComparer.Ordinal)
                .ToList();

            var unassigned = new List<string>();
            foreach (var testClass in classes)
            {
                bool hasUnassignedMethod = false;
                foreach (var method in testClass.Methods)
                {
                    if (manualFilters.Any(f => f.Evaluate(method) != Tri.False))
                    {
                        continue;
                    }

                    if (method.CertainCategories.Concat(method.PossibleCategories).Any(deliberate.Contains))
                    {
                        continue;
                    }

                    hasUnassignedMethod = true;
                    break;
                }

                if (hasUnassignedMethod)
                {
                    unassigned.Add(testClass.VsTestName);
                }
            }

            if (unassigned.Count == 0)
            {
                continue;
            }

            int bucketCount = Math.Min(options.AutoShardCount, unassigned.Count);
            var buckets = Enumerable.Range(0, bucketCount).Select(_ => new List<string>()).ToArray();
            foreach (var className in unassigned)
            {
                int bucket = (int)(Fnv1a64(className) % (ulong)bucketCount);
                buckets[bucket].Add(className);
            }

            var categoryPrefix = manifestExcluded.Count == 0
                ? string.Empty
                : string.Join('&', manifestExcluded.Select(c => $"Category!={c}")) + "&";

            for (int i = 0; i < bucketCount; i++)
            {
                if (buckets[i].Count == 0)
                {
                    continue;
                }

                buckets[i].Sort(StringComparer.Ordinal);
                var shardName = $"{options.AutoShardPrefix}{i + 1:D2}";
                var classClauses = string.Join('|', buckets[i].Select(c => $"FullyQualifiedName~{VsTestFilter.Escape(c)}."));
                var filter = $"{categoryPrefix}({classClauses})";

                var shardObj = new JsonObject
                {
                    ["name"] = shardName,
                    ["project"] = project,
                    ["framework"] = framework,
                    ["filter"] = filter,
                };
                outputShards.Add(shardObj.DeepClone());

                shardObj["classes"] = new JsonArray(buckets[i].Select(c => (JsonNode)c).ToArray());
                generatedShards.Add(shardObj);
                totalAssigned += buckets[i].Count;
            }
        }

        var result = new JsonObject
        {
            ["schemaVersion"] = 1,
            ["assignedClasses"] = totalAssigned,
            ["autoShardCount"] = generatedShards.Count,
            ["generatedShards"] = generatedShards,
            ["shards"] = outputShards,
        };

        File.WriteAllText(options.Out, result.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"Assigned {totalAssigned} unassigned test class(es) into {generatedShards.Count} deterministic auto-shard(s); wrote {options.Out}");
        return 0;
    }

    /// <summary>Stable 64-bit FNV-1a hash over UTF-8 bytes so bucket assignment never drifts across runtimes or platforms.</summary>
    internal static ulong Fnv1a64(string value)
    {
        const ulong offsetBasis = 14695981039346656037UL;
        const ulong prime = 1099511628211UL;
        ulong hash = offsetBasis;
        foreach (byte b in Encoding.UTF8.GetBytes(value))
        {
            hash ^= b;
            hash *= prime;
        }

        return hash;
    }
}
