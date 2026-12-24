using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Clustering;

/// <summary>
/// Files saved by the 0.236.1 release, one per clustering model with its default options, trained on 48 rows. Each must predict what
/// that release predicts for its own file. The fixture has the labels that the release gives <see cref="Rows"/>.
/// </summary>
public class OlderReleaseFilesTests
{
    private static readonly Lazy<JObject> Models = new(() => (JObject?)JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "IntegrationTests", "Clustering", "ReferenceData", "clustering_files_0.236.1.json")))["models"]
        ?? throw new InvalidDataException("No models."));

    public static IEnumerable<object[]> Names() => Models.Value.Properties().Select(model => new object[] { model.Name });

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Names))]
    public async Task A_file_of_an_older_release_predicts_as_it_did(string name)
    {
        await Task.Yield();
        var entry = Models.Value[name] ?? throw new InvalidDataException(name);
        byte[] file = Convert.FromBase64String((string?)entry["file"] ?? throw new InvalidDataException(name));
        double[] expected = (entry["labels"] ?? throw new InvalidDataException(name)).Select(label => (double)label).ToArray();
        var rows = Rows();

        var loaded = New(name);
        loaded.Deserialize(file);
        Assert.Equal(expected, loaded.Predict(rows).ToArray());
        Assert.Equal(expected, loaded.DeepCopy().Predict(rows).ToArray());

        var again = New(name);
        again.Deserialize(loaded.Serialize());
        Assert.Equal(expected, again.Predict(rows).ToArray());

        // Nothing of an earlier fit is left, and a new fit does not use anything of the file.
        var trained = New(name);
        trained.Train(rows);
        var current = trained.Predict(rows).ToArray();
        trained.Deserialize(file);
        Assert.Equal(expected, trained.Predict(rows).ToArray());
        if (IsComparableAfterAnotherFit(name))
        {
            trained.Train(rows);
            Assert.Equal(current, trained.Predict(rows).ToArray());
        }
    }

    // The options of the file replace those of the instance, so this holds for models without random draws whose defaults did not change.
    private static bool IsComparableAfterAnotherFit(string name) => name is "Density.DBSCAN" or "Density.HDBSCAN" or "Subspace.SUBCLU";

    private static ClusteringBase<double> New(string name)
    {
        var type = typeof(KMeans<>).Assembly.GetType($"AiDotNet.Clustering.{name}`1") ?? throw new InvalidDataException($"No model {name}.");
        var constructor = type.MakeGenericType(typeof(double)).GetConstructors().First(c => c.GetParameters().All(parameter => parameter.IsOptional));
        return (ClusteringBase<double>)constructor.Invoke(constructor.GetParameters().Select(parameter => parameter.DefaultValue).ToArray());
    }

    /// <summary>The 48 training rows, then 60 rows in and around their range.</summary>
    private static Matrix<double> Rows()
    {
        var rows = new Matrix<double>(108, 2);
        for (int i = 0; i < 48; i++)
        {
            for (int j = 0; j < 2; j++) rows[i, j] = 2 + j + Math.Sin(0.37 * i + 1.3 * j) + 0.02 * i;
        }

        for (int i = 0; i < 60; i++)
        {
            rows[48 + i, 0] = 0.5 + 0.5 * (i % 10);
            rows[48 + i, 1] = 1.5 + 0.8 * (i / 10);
        }

        return rows;
    }
}
