// Writes result files with the last release that stored the training rows in them, and what each model predicts.
using System.Globalization;
using System.IO.Compression;
using AiDotNet;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Clustering.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
AiDotNetEngine.ResetToCpu();
string dir = args[0]; Directory.CreateDirectory(dir);
const int n = 24; var x = new Matrix<double>(n, 3); var y = new Vector<double>(n);
for (int i = 0; i < n; i++) { x[i, 0] = i + 3; x[i, 1] = Math.Sin(i); x[i, 2] = i % 7 + (i % 2) * 40; y[i] = 73913701.0 + 1000.0 * i; }
var probe = new Matrix<double>(5, 3); for (int i = 0; i < 5; i++) { probe[i, 0] = i * 4 + 0.5; probe[i, 1] = Math.Cos(i); probe[i, 2] = i * 9; }
void Write(string name, IFullModel<double, Matrix<double>, Vector<double>> model, bool targets)
{
    try
    {
        var b = new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(model);
        var r = targets ? b.Build(x, y) : b.Build(x);
        var expected = r.Predict(probe); var bytes = r.Serialize(); string text = System.Text.Encoding.UTF8.GetString(bytes);
        int found = 0; for (int i = 0; i < n; i++) if (text.Contains(((long)y[i]).ToString(CultureInfo.InvariantCulture))) found++;
        var loaded = new AiModelBuilder<double, Matrix<double>, Vector<double>>().DeserializeModel(bytes).Predict(probe);
        double gap = 0; for (int i = 0; i < 5; i++) gap = Math.Max(gap, Math.Abs(loaded[i] - expected[i]));
        if ((targets && found == 0) || !(gap <= 1e-9))
            throw new InvalidDataException($"Invalid fixture: {found} targets, reload gap {gap}");
        using (var f = File.Create(Path.Combine(dir, name + ".json.gz"))) using (var g = new GZipStream(f, CompressionLevel.Optimal)) g.Write(bytes, 0, bytes.Length);
        File.WriteAllText(Path.Combine(dir, name + ".expected.txt"), string.Join("\n", Enumerable.Range(0, 5).Select(i => expected[i].ToString("R", CultureInfo.InvariantCulture))));
        Console.WriteLine($"{name}: {bytes.Length} bytes, targets in file {found}, gap after loading in the same release {gap}");
    }
    catch (Exception e) { Console.Error.WriteLine($"{name}: {e.GetType().Name} {e.Message}"); Environment.ExitCode = 1; }
}
Write("ridge", new RidgeRegression<double>(), true);
Write("tree", new DecisionTreeRegression<double>(), true);
Write("forest", new RandomForestRegression<double>(new AiDotNet.Models.Options.RandomForestRegressionOptions { NumberOfTrees = 3, Seed = 1 }), true);
Write("kmeans", new KMeans<double>(new KMeansOptions<double> { NumClusters = 3, Seed = 1 }), false);
