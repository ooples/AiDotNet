// Writes what the referenced AiDotNet release saves on the runtime this program runs on: random generators with the
// numbers each draws next, and small trained models with their predictions.
// Run once per runtime: dotnet run -c Release -f net10.0 -- write <output file>, then the same with -f net471.
// "read <file>" loads such a file on this runtime and prints how far the predictions are off.
using System;
using System.IO;
using System.Linq;
using AiDotNet.Models;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tests.UnitTests.Models;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

string runtime = RuntimeFileModels.Runtime;
if (args[0] == "read")
{
    var document = JObject.Parse(File.ReadAllText(args[1]));
    foreach (var model in document["models"] ?? throw new InvalidDataException("The file has no models."))
    {
        string name = Text(model, "name");
        string label = $"LINE {document["release"]} {document["runtime"]} -> {runtime} {name}: ";
        try
        {
            double[] actual = RuntimeFileModels.LoadAndPredict(name, Convert.FromBase64String(Text(model, "saved")));
            double[] expected = model["output"]?.ToObject<double[]>() ?? throw new InvalidDataException("The model has no predictions.");
            Console.WriteLine(label + "largest difference " + expected.Zip(actual, (a, b) => Math.Abs(a - b)).Max().ToString("E1"));
        }
        catch (Exception ex)
        {
            Console.WriteLine(label + ex.GetType().Name + " " + ex.Message.Split('\n')[0]);
        }
    }

    return;
}

(string Name, Func<Random> Create, int Draws)[] generators =
[
    ("seeded", () => RandomHelper.CreateSeededRandom(173), 257),
    ("seeded, nothing drawn", () => RandomHelper.CreateSeededRandom(173), 0),
    ("secure, seeded", () => RandomHelper.CreateSecureSeededRandom(173), 257),
    ("System.Random, seeded", () => new Random(173), 257),
    ("System.Random, no seed", () => new Random(), 257),
];
var states = new JArray();
foreach (var (name, create, draws) in generators)
{
    Random random = create();
    for (int i = 0; i < draws; i++) random.Next();
    var registry = new ModelStateRegistry<double>();
    registry.DeclareRandom("rng", () => random);
    using var stream = new MemoryStream();
    using (var writer = new BinaryWriter(stream)) registry.WriteAll(writer);
    states.Add(new JObject
    {
        ["name"] = name,
        ["saved"] = Convert.ToBase64String(stream.ToArray()),
        ["next"] = new JArray(Enumerable.Range(0, 64).Select(_ => (object)random.Next()).ToArray()),
    });
}

var models = new JArray();
foreach (string name in RuntimeFileModels.Names)
{
    var (saved, output) = RuntimeFileModels.TrainAndSave(name);
    models.Add(new JObject { ["name"] = name, ["saved"] = Convert.ToBase64String(saved), ["output"] = new JArray(output.Select(v => (object)v).ToArray()) });
}

string release = typeof(ModelStateRegistry<double>).Assembly.GetName().Version?.ToString(3) ?? string.Empty;
File.WriteAllText(args[1], new JObject { ["release"] = release, ["runtime"] = runtime, ["states"] = states, ["models"] = models }.ToString(Formatting.None));
Console.WriteLine($"LINE wrote {release} {runtime}: {new FileInfo(args[1]).Length} bytes; " + string.Join(", ", models.Select(m => $"{m["name"]} {Text(m, "saved").Length}")));

static string Text(JToken entry, string field) =>
    entry[field]?.Value<string>() ?? throw new InvalidDataException($"The entry has no {field}.");
