using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using AiDotNet.Interfaces;
using AiDotNet.Models.Results;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;
using IModel = AiDotNet.Interfaces.IFullModel<
    double, AiDotNet.Tensors.LinearAlgebra.Matrix<double>, AiDotNet.Tensors.LinearAlgebra.Vector<double>>;

namespace AiDotNet.Tests.IntegrationTests.Models;

/// <summary>
/// Finds every model that implements <see cref="IFitReport{T}"/>, in the library and in every loaded assembly that uses
/// it, and checks that its report survives saving, loading, cloning and the builder.
/// </summary>
/// <remarks>
/// A new model needs no change here unless it cannot train on <see cref="DefaultData"/>; then add its data to
/// <see cref="OwnData"/>. A model without a usable constructor or of another input type fails instead of being skipped.
/// </remarks>
public class FitReportContractTests
{
    // Keyed by the generic type definition for generic models.
    private static readonly Dictionary<Type, Func<(Matrix<double> X, Vector<double> Y)>> OwnData = new();

    private static (Matrix<double> X, Vector<double> Y) DefaultData()
    {
        var random = new Random(7);
        var x = new Matrix<double>(60, 3);
        var y = new Vector<double>(60);
        for (int i = 0; i < x.Rows; i++)
        {
            y[i] = i % 2;
            for (int j = 0; j < x.Columns; j++) x[i, j] = 1.0 + j + (j + 1) * 0.4 * y[i] + random.NextDouble();
        }

        return (x, y);
    }

    private static List<Type> ReportingModels()
    {
        var library = typeof(IFitReport<>).Assembly;
        var found = new List<Type>();
        foreach (var assembly in AppDomain.CurrentDomain.GetAssemblies())
        {
            bool uses = assembly.GetReferencedAssemblies().Any(name => name.Name == library.GetName().Name);
            if (assembly != library && !uses) continue;
            Type[] types;
            try
            {
                types = assembly.GetTypes();
            }
            catch (ReflectionTypeLoadException partly)
            {
                types = partly.Types.OfType<Type>().ToArray();
            }

            foreach (var type in types)
            {
                bool reports = type.GetInterfaces().Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IFitReport<>));
                if (!reports || !type.IsClass || type.IsAbstract || (assembly != library && !type.IsVisible)) continue;
                var closed = !type.IsGenericTypeDefinition ? type
                    : type.GetGenericArguments().Length == 1 ? type.MakeGenericType(typeof(double))
                    : type.MakeGenericType(typeof(double), typeof(Matrix<double>), typeof(Vector<double>));
                if (typeof(IFitReport<double>).IsAssignableFrom(closed)) found.Add(closed);
            }
        }

        return found;
    }

    public static IEnumerable<object[]> ModelNames()
        => ReportingModels().Select(type => new object[] { type.ToString() }).OrderBy(row => (string)row[0], StringComparer.Ordinal);

    private static IModel Create(Type type)
    {
        var constructor = type.GetConstructors().OrderBy(c => c.GetParameters().Length)
            .FirstOrDefault(c => c.GetParameters().All(p => p.IsOptional));
        Assert.True(constructor is not null, $"{type} has no constructor that works without arguments.");
        object? made = constructor?.Invoke(constructor.GetParameters().Select(p => p.DefaultValue).ToArray());
        return Assert.IsAssignableFrom<IModel>(made);
    }

    private static string Describe(object? model)
    {
        var report = Assert.IsAssignableFrom<IFitReport<double>>(model);
        string history = report.ObjectiveHistory is { } values
            ? string.Join(" ", values.ToArray().Select(v => v.ToString("R", CultureInfo.InvariantCulture)))
            : "null";
        return $"iterations {report.IterationCount?.ToString() ?? "null"}, converged {report.Converged?.ToString() ?? "null"}, " +
               $"reason {report.StopReason?.ToString() ?? "null"}, message {report.StopMessage ?? "null"}, history {history}";
    }

    private const string Nothing = "iterations null, converged null, reason null, message null, history null";

    private static void Check(Func<IModel> create, Matrix<double> x, Vector<double> y)
    {
        var model = create();
        Assert.Equal(Nothing, Describe(model));
        model.Train(x, y);
        string expected = Describe(model);
        Assert.NotEqual(Nothing, expected);

        var loaded = create();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, Describe(loaded));

        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".aidn");
        try
        {
            model.SaveModel(path);
            var opened = create();
            opened.LoadModel(path);
            Assert.Equal(expected, Describe(opened));
        }
        finally
        {
            File.Delete(path);
        }

        Assert.Equal(expected, Describe(model.Clone()));
        Assert.Equal(expected, Describe(model.DeepCopy()));

        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>().ConfigureModel(create()).Build(x, y);
        string built = Describe(result.FitReport);
        Assert.NotEqual(Nothing, built);
        var restored = new AiModelResult<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(result.Serialize());
        Assert.Equal(built, Describe(restored.FitReport));
    }

    [Theory]
    [MemberData(nameof(ModelNames))]
    public void TheReport_IsSavedLoadedAndCloned(string name)
    {
        var type = ReportingModels().Single(candidate => candidate.ToString() == name);
        var key = type.IsGenericType ? type.GetGenericTypeDefinition() : type;
        var (x, y) = OwnData.TryGetValue(key, out var own) ? own() : DefaultData();
        Check(() => Create(type), x, y);
    }

    [Fact]
    public void Discovery_FindsTheLibrarysModelsAndAUsersOwn()
    {
        var found = ReportingModels();
        Assert.Contains(typeof(LogisticRegression<double>), found);
        Assert.Contains(typeof(UsersRoundModel), found);
    }

    [Fact]
    public void AModelThatDoesNotSaveItsReport_IsCaught()
    {
        var (x, y) = DefaultData();
        Assert.Throws<Xunit.Sdk.EqualException>(() => Check(() => new ForgetfulModel(), x, y));
    }

    [Fact]
    public void AModelWithoutRounds_HasNoReport()
    {
        var (x, y) = DefaultData();
        var result = new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new MultipleRegression<double>()).Build(x, y);
        Assert.Null(result.FitReport);
    }

    // Loses the report on load. It is private, so the discovery above leaves it out.
    private sealed class ForgetfulModel : UsersRoundModel
    {
        public override void Deserialize(byte[] modelData)
        {
            base.Deserialize(modelData);
            Report(-1, Array.Empty<double>());
        }
    }
}

/// <summary>A model as a user of the library would write it: it finds the mean of the target by halving the distance.</summary>
public partial class UsersRoundModel : RegressionBase<double>, IFitReport<double>
{
    private int _rounds = -1;
    private double[] _errors = Array.Empty<double>();

    public int? IterationCount => _rounds < 0 ? null : _rounds;

    public bool? Converged => null;

    public AiDotNet.Enums.SolverStopReason? StopReason => null;

    public string? StopMessage => null;

    public Vector<double>? ObjectiveHistory => _rounds < 0 ? null : new Vector<double>(_errors);

    protected void Report(int rounds, double[] errors)
    {
        _rounds = rounds;
        _errors = errors;
    }

    public override void Train(Matrix<double> x, Vector<double> y)
    {
        double mean = y.ToArray().Average();
        double value = 0.0;
        var errors = new double[5];
        for (int round = 0; round < errors.Length; round++)
        {
            value += (mean - value) / 2.0;
            errors[round] = Math.Abs(mean - value);
        }

        Coefficients = new Vector<double>(x.Columns);
        Intercept = value;
        Report(errors.Length, errors);
    }

    public override byte[] Serialize() => Encoding.UTF8.GetBytes(new JObject
    {
        ["model"] = Convert.ToBase64String(base.Serialize()),
        ["rounds"] = _rounds,
        ["errors"] = new JArray(_errors.Cast<object>().ToArray()),
    }.ToString());

    public override void Deserialize(byte[] modelData)
    {
        var saved = JObject.Parse(Encoding.UTF8.GetString(modelData));
        base.Deserialize(Convert.FromBase64String((string?)saved["model"] ?? string.Empty));
        Report((int?)saved["rounds"] ?? -1, saved["errors"]?.Select(v => (double)v).ToArray() ?? Array.Empty<double>());
    }

    public override IFullModel<double, Matrix<double>, Vector<double>> DeepCopy()
    {
        var copy = new UsersRoundModel();
        copy.Deserialize(Serialize());
        return copy;
    }

    public override IFullModel<double, Matrix<double>, Vector<double>> Clone() => DeepCopy();
}
