using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace AiDotNet.TestImpact.TypeImpact;

/// <summary>
/// Deterministically assigns test classes and unassigned methods not covered by any manual shard
/// filter into balanced auto-generated shards so new tests land in exactly one shard without manual
/// hardcoding.
/// </summary>
internal static class ShardAssignmentGenerator
{
    private static readonly Regex ExcludedCategory = new(@"Category\s*!=\s*([^&|()\s]+)", RegexOptions.None, TimeSpan.FromSeconds(1));

    public static int Run(AssemblyIndex index, Options options)
    {
        var manifest = JsonNode.Parse(File.ReadAllText(options.Shards))?.AsArray()
            ?? throw new InvalidDataException($"{options.Shards} is not a JSON array of shards");

        var outputShards = new JsonArray();
        var usedNames = new HashSet<string>(StringComparer.Ordinal);
        int totalAssignedUnits = 0;
        int generatedShardCount = 0;
        int nextAutoIndex = 1;

        // Preserve all existing non-auto shards of indexed projects AND all shards of unindexed
        // projects verbatim so regeneration is idempotent and never drops unindexed projects.
        foreach (var shard in manifest)
        {
            if (shard is null)
            {
                continue;
            }

            var project = (string?)shard["project"] ?? string.Empty;
            var name = (string?)shard["name"] ?? string.Empty;
            bool isIndexedProject = options.Projects.ContainsKey(project);
            if (!isIndexedProject || !name.StartsWith(options.AutoShardPrefix, StringComparison.Ordinal))
            {
                outputShards.Add(shard.DeepClone());
                if (name.Length > 0)
                {
                    usedNames.Add(name);
                }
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

            // Each unassigned item is either a whole class (when zero methods in the class are
            // covered by manual shards) or individual exact method clauses (when a class has mixed
            // partial coverage so already-covered methods are never duplicated).
            var unassignedClauses = new List<(string Key, string Clause)>();
            foreach (var testClass in classes)
            {
                int coveredCount = 0;
                var unassignedMethods = new List<TestMethod>();
                foreach (var method in testClass.Methods)
                {
                    if (manualFilters.Any(f => f.Evaluate(method) != Tri.False))
                    {
                        coveredCount++;
                        continue;
                    }

                    if (method.CertainCategories.Concat(method.PossibleCategories).Any(deliberate.Contains))
                    {
                        continue;
                    }

                    unassignedMethods.Add(method);
                }

                if (unassignedMethods.Count == 0)
                {
                    continue;
                }

                if (coveredCount == 0)
                {
                    unassignedClauses.Add((testClass.VsTestName, $"FullyQualifiedName~{VsTestFilter.Escape(testClass.VsTestName)}."));
                }
                else
                {
                    foreach (var method in unassignedMethods.OrderBy(m => m.FullyQualifiedName, StringComparer.Ordinal))
                    {
                        unassignedClauses.Add((method.FullyQualifiedName, $"FullyQualifiedName={VsTestFilter.Escape(method.FullyQualifiedName)}"));
                    }
                }
            }

            if (unassignedClauses.Count == 0)
            {
                continue;
            }

            int bucketCount = Math.Min(options.AutoShardCount, unassignedClauses.Count);
            var buckets = Enumerable.Range(0, bucketCount).Select(_ => new List<(string Key, string Clause)>()).ToArray();
            foreach (var item in unassignedClauses)
            {
                int bucket = (int)(Fnv1a64(item.Key) % (ulong)bucketCount);
                buckets[bucket].Add(item);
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

                buckets[i].Sort((a, b) => StringComparer.Ordinal.Compare(a.Key, b.Key));
                string shardName;
                do
                {
                    shardName = $"{options.AutoShardPrefix}{nextAutoIndex++:D2}";
                }
                while (!usedNames.Add(shardName));

                var clauses = string.Join('|', buckets[i].Select(c => c.Clause));
                var filter = $"{categoryPrefix}({clauses})";

                var shardObj = new JsonObject
                {
                    ["name"] = shardName,
                    ["project"] = project,
                    ["framework"] = framework,
                    ["filter"] = filter,
                };
                outputShards.Add(shardObj);
                generatedShardCount++;
                totalAssignedUnits += buckets[i].Count;
            }
        }

        // Write in the exact consumer schema: top-level `shard:` YAML for .yml/.yaml, or a bare
        // JSON array for .json (never a `{ shards: [...] }` wrapper).
        if (options.Out.EndsWith(".yml", StringComparison.OrdinalIgnoreCase) ||
            options.Out.EndsWith(".yaml", StringComparison.OrdinalIgnoreCase))
        {
            File.WriteAllText(options.Out, SerializeAsShardYaml(outputShards));
        }
        else
        {
            File.WriteAllText(options.Out, outputShards.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        }

        // Immediately re-validate the generated manifest: zero unassigned, zero duplicates, zero
        // duplicate shard names.
        var (unassignedTotal, duplicateTotal, duplicateNamesTotal, _) =
            ShardInventory.Evaluate(index, outputShards, options, failOnDuplicates: true, quiet: false);
        if (unassignedTotal > 0 || duplicateTotal > 0 || duplicateNamesTotal > 0)
        {
            Console.WriteLine($"::error::Generated shard manifest failed re-validation: {unassignedTotal} unassigned, {duplicateTotal} duplicate(s), {duplicateNamesTotal} duplicate shard name(s).");
            return 1;
        }

        Console.WriteLine($"Assigned {totalAssignedUnits} unassigned test target(s) into {generatedShardCount} deterministic auto-shard(s); re-validated and wrote {options.Out}");
        return 0;
    }

    /// <summary>Serializes a shard array into the exact `.github/test-shards.yml` top-level `shard:` YAML schema.</summary>
    internal static string SerializeAsShardYaml(JsonArray shards)
    {
        var sb = new StringBuilder();
        sb.AppendLine("shard:");
        foreach (var node in shards)
        {
            if (node is not JsonObject obj)
            {
                continue;
            }

            bool first = true;
            foreach (var (key, value) in obj)
            {
                var prefix = first ? "  - " : "    ";
                first = false;
                sb.Append(prefix).Append(key).Append(": ").AppendLine(FormatYamlValue(value));
            }
        }

        return sb.ToString();
    }

    private static string FormatYamlValue(JsonNode? node)
    {
        if (node is null)
        {
            return "null";
        }

        if (node is JsonValue val)
        {
            if (val.TryGetValue<bool>(out var b))
            {
                return b ? "true" : "false";
            }

            if (val.TryGetValue<long>(out var l))
            {
                return l.ToString(System.Globalization.CultureInfo.InvariantCulture);
            }

            if (val.TryGetValue<double>(out var d))
            {
                return d.ToString(System.Globalization.CultureInfo.InvariantCulture);
            }

            if (val.TryGetValue<string>(out var s))
            {
                return "'" + s.Replace("'", "''") + "'";
            }
        }

        return node.ToJsonString();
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
