using System.Collections;
using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Writes regression models with their answers and options, or opens such files. Every type is written twice: at the
/// defaults of the version that writes it, and (name.other) with other values, so that a file which loses an option shows.
/// </summary>
internal static class Regressors
{
    // The types whose training, options or checks changed, and those that share a changed base class.
    private static readonly string[] Names =
    {
        "AdaBoostR2Regression", "BayesianRegression", "BetaRegression", "ConditionalInferenceTreeRegression", "DARTRegression",
        "DecisionTreeRegression", "DeepHit", "DeepSurv", "ElasticNetRegression", "ExtremelyRandomizedTreesRegression",
        "GAMLSSRegression", "GammaRegression", "GaussianProcessRegression", "GradientBoostingRegression",
        "HistGradientBoostingRegression", "InverseGaussianRegression", "IsotonicRegression", "KernelRidgeRegression",
        "KNearestNeighborsRegression", "LassoRegression", "M5ModelTree", "MixedEffectsModel",
        "MultilayerPerceptronRegression", "MultipleRegression", "MultivariateRegression", "NegativeBinomialRegression",
        "NeuralNetworkRegression", "NGBoostRegression", "PartialLeastSquaresRegression", "PoissonRegression",
        "PolynomialRegression", "PrincipalComponentRegression", "QuantileRegression", "QuantileRegressionForests",
        "RadialBasisFunctionRegression", "RandomForestRegression", "RidgeRegression", "RobustRegression", "SimpleRegression",
        "SplineRegression", "StepwiseRegression", "SuperLearner", "SupportVectorRegression", "SymbolicRegression",
        "TweedieRegression", "WeightedRegression", "ZeroInflatedRegression",
    };

    // Set where the options have such a name; none is a default of either version.
    private static readonly Dictionary<string, object> OtherValues = new()
    {
        ["MaxDepth"] = 4, ["MinSamplesSplit"] = 9, ["MinSamplesLeaf"] = 3, ["MaxFeatures"] = 0.8, ["NumberOfTrees"] = 23,
        ["NumberOfEstimators"] = 23, ["NumberOfIterations"] = 31, ["LearningRate"] = 0.03, ["DropoutRate"] = 0.2,
        ["SkipDropRate"] = 0.3, ["PruningFactor"] = 0.2, ["SmoothingConstant"] = 7.0, ["NumFolds"] = 4,
        ["MaxOuterIterations"] = 33, ["Tolerance"] = 1e-5, ["Epochs"] = 13, ["BatchSize"] = 16, ["K"] = 4, ["Alpha"] = 0.01,
    };

    public static int Run(bool save, string folder, string[]? wanted)
    {
        Directory.CreateDirectory(folder);
        string results = Path.Combine(folder, save ? "save-regressors.tsv" : "load-regressors.tsv");
        File.WriteAllText(results, "model\tresult\tnote\n");
        foreach (string name in Names.Where(n => wanted is null || wanted.Contains(n)))
        {
            foreach (bool other in new[] { false, true })
            {
                string id = other ? name + ".other" : name, file = Path.Combine(folder, id), result;
                try { result = save ? Save(name, other, file) : Load(name, file); }
                catch (Exception problem) { result = "ERROR\t" + Reason(problem); }
                File.AppendAllText(results, $"{id}\t{result}\n");
                Console.WriteLine($"{id}\t{result}");
            }
        }

        return 0;
    }

    private static string Save(string name, bool other, string file)
    {
        var model = Create(name, other);
        Train(name, model, 1);
        File.WriteAllBytes(file + ".bin", model.Serialize());
        File.WriteAllLines(file + ".answers", Answers(name, model).Select(v => v.ToString("R")));
        File.WriteAllLines(file + ".options", Options(model).Select(o => $"{o.Key}\t{o.Value}"));
        return "saved\t";
    }

    private static string Load(string name, string file)
    {
        if (!File.Exists(file + ".bin")) return "no file\t";
        byte[] bytes = File.ReadAllBytes(file + ".bin");
        // The opening model has this version's defaults, as in a program that was updated.
        var model = Create(name, null);
        try { model.Deserialize(bytes); }
        catch (Exception refusal) { return "refused\t" + Reason(refusal); }

        string answers = Compare(File.ReadAllLines(file + ".answers").Select(double.Parse).ToArray(), Answers(name, model));
        if (answers.Length > 0) return "DIFFERENT\t" + answers;

        var now = Options(model);
        var changed = new List<string>();
        var gone = new List<string>();
        foreach (string line in File.ReadAllLines(file + ".options"))
        {
            string[] option = line.Split('\t');
            if (!now.TryGetValue(option[0], out string? value)) gone.Add(option[0]);
            else if (value != option[1]) changed.Add($"{option[0]} {option[1]} -> {value}");
        }

        string note = gone.Count == 0 ? "" : "; no longer an option: " + string.Join(", ", gone);
        string copied = Compare(Answers(name, model), Answers(name, model.Clone()));
        if (copied.Length > 0) return "COPY DIFFERS\t" + copied + note;

        // The same file opened twice must also train on alike.
        var twin = Create(name, null);
        twin.Deserialize(bytes);
        Train(name, model, 2);
        Train(name, twin, 2);
        double[] trained = Answers(name, model);
        string continued = Compare(trained, Answers(name, twin));
        if (continued.Length > 0) return "TRAINS ON DIFFERENTLY\t" + continued + note;
        if (trained.Any(v => !double.IsFinite(v))) note = "; no finite answer after training on" + note;
        return changed.Count > 0
            ? "OPTIONS CHANGED\t" + string.Join(", ", changed) + note
            : "same answers\toptions kept, copies and trains on alike" + note;
    }

    // Without a value for other: the defaults, but a seed only when writing.
    private static IFullModel<double, Matrix<double>, Vector<double>> Create(string name, bool? other)
    {
        var type = typeof(RidgeRegression<>).Assembly.GetTypes()
            .Single(t => t.Name == name + "`1" && t.Namespace!.StartsWith("AiDotNet.Regression")).MakeGenericType(typeof(double));
        var constructor = type.GetConstructors().Where(c => c.GetParameters().Any(p => IsOptions(p.ParameterType)))
            .OrderBy(c => c.GetParameters().Length).First();
        object?[] given = constructor.GetParameters().Select(p =>
        {
            if (IsOptions(p.ParameterType)) return Fill(Activator.CreateInstance(p.ParameterType)!, other);
            if (typeof(IEnumerable).IsAssignableFrom(p.ParameterType))
                return new IFullModel<double, Matrix<double>, Vector<double>>[] { new MultipleRegression<double>(), new RidgeRegression<double>() };
            return p.HasDefaultValue ? p.DefaultValue : null;
        }).ToArray();
        return (IFullModel<double, Matrix<double>, Vector<double>>)constructor.Invoke(given);
    }

    private static bool IsOptions(Type type) => type.IsClass && !type.IsAbstract && type.Name.Split('`')[0].EndsWith("Options");

    private static object Fill(object options, bool? other)
    {
        if (other is null) return options;
        if (Writable(options, "Seed") is { } seed) seed.SetValue(options, 42);
        if (other is false) return options;
        foreach (var (name, value) in OtherValues)
        {
            if (Writable(options, name) is not { } property) continue;
            var target = Nullable.GetUnderlyingType(property.PropertyType) ?? property.PropertyType;
            if (target == value.GetType()) property.SetValue(options, value);
        }

        return options;
    }

    private static PropertyInfo? Writable(object options, string name) => options.GetType()
        .GetProperties().FirstOrDefault(p => p.Name == name && p.SetMethod is { IsPublic: true });

    private static SortedDictionary<string, string> Options(object model)
    {
        // Some models report only the options of their base class, so their own field counts first.
        var options = model.GetType().GetField("_options", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(model)
            ?? model.GetType().GetMethod("GetOptions", Type.EmptyTypes)!.Invoke(model, null)!;
        var values = new SortedDictionary<string, string>(StringComparer.Ordinal);
        foreach (var property in options.GetType().GetProperties().Where(p => p.CanRead && p.GetIndexParameters().Length == 0))
        {
            var kind = Nullable.GetUnderlyingType(property.PropertyType) ?? property.PropertyType;
            if (!kind.IsPrimitive && !kind.IsEnum) continue;
            object? value = property.GetValue(options);
            values[property.Name] = value is double number ? number.ToString("R") : value?.ToString() ?? "null";
        }

        return values;
    }

    private static void Train(string name, IFullModel<double, Matrix<double>, Vector<double>> model, int salt)
    {
        var x = Table(name, 120, salt);
        var noise = new Random(500 + salt);
        var y = new Vector<double>(x.Rows);
        for (int i = 0; i < x.Rows; i++)
        {
            double score = 3.0 + (0.8 * x[i, 0]) + (x.Columns > 1 ? (0.5 * x[i, 1] * x[i, 1]) - (0.4 * x[i, 2]) : 0.0) + (0.2 * noise.NextDouble());
            y[i] = name switch
            {
                "BetaRegression" => 1.0 / (1.0 + Math.Exp(3.0 - score)),
                "PoissonRegression" or "NegativeBinomialRegression" => Math.Floor(score + noise.NextDouble()),
                "ZeroInflatedRegression" => noise.NextDouble() < 0.3 ? 0.0 : Math.Floor(score + noise.NextDouble()),
                _ => score,
            };
        }

        model.Train(x, y);
    }

    private static double[] Answers(string name, IFullModel<double, Matrix<double>, Vector<double>> model) =>
        model.Predict(Table(name, 40, 9)).ToArray();

    private static Matrix<double> Table(string name, int rows, int salt)
    {
        var random = new Random(100 + salt);
        var x = new Matrix<double>(rows, name is "IsotonicRegression" or "SimpleRegression" ? 1 : 4);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < x.Columns; j++) x[i, j] = (random.NextDouble() * 2) - 1;
        return x;
    }

    // Empty when equal. A value that is not a number must be the same in both.
    private static string Compare(double[] then, double[] now)
    {
        if (then.Length != now.Length) return $"{then.Length} values then, {now.Length} now";
        double gap = 0.0;
        for (int i = 0; i < then.Length; i++)
        {
            if (then[i].Equals(now[i])) continue;
            double one = Math.Abs(then[i] - now[i]) / Math.Max(1.0, Math.Abs(then[i]));
            if (!double.IsFinite(one)) return $"row {i}: {then[i]:G6} then, {now[i]:G6} now";
            gap = Math.Max(gap, one);
        }

        return gap <= 1e-9 ? "" : "largest gap " + gap.ToString("G4");
    }

    private static string Reason(Exception problem)
    {
        while (problem is TargetInvocationException or AggregateException && problem.InnerException is { } inner) problem = inner;
        return $"{problem.GetType().Name}: {problem.Message.Replace('\n', ' ').Replace('\r', ' ').Replace('\t', ' ')}";
    }
}
