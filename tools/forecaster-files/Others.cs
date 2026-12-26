using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Finance.Portfolio;
using AiDotNet.Finance.Risk;
using AiDotNet.Finance.Trading.Agents;
using AiDotNet.Finance.Volatility;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;

/// <summary>Writes trading agents, risk networks, HAR-RV and Black-Litterman with their answers, or opens such files.</summary>
internal static class Others
{
    private const int StateSize = 22, Actions = 3;

    // How to make one, train it a little, read and write it, and ask it. More: every number that must also be equal.
    private sealed record Case(string Name, Func<object> Create, Action<object> Train, Func<object, double[]> Answer);

    private static NeuralNetworkArchitecture<double> Network(int inputs, int outputs) => new(
        inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
        complexity: NetworkComplexity.Medium, inputSize: inputs, outputSize: outputs);

    private static T Plain<T>(T options) where T : TradingAgentOptions<double>
    {
        options.StateSize = StateSize;
        options.ActionSize = Actions;
        options.LearningRate = 0.001;
        options.DiscountFactor = 0.99;
        options.BatchSize = 64;
        options.ReplayBufferSize = 10_000;
        options.HiddenLayers = new[] { 128, 64 };
        options.Seed = 42;
        options.WarmupSteps = 64;
        return options;
    }

    private static double[] Values(int count, int salt)
    {
        var random = new Random(1000 + salt);
        return Enumerable.Range(0, count).Select(_ => (random.NextDouble() * 2) - 1).ToArray();
    }

    private static Tensor<double> Table(int rows, int columns, int salt) => new(new[] { rows, columns }, new Vector<double>(Values(rows * columns, salt)));

    private static void Trade(object model)
    {
        var agent = (TradingAgentBase<double>)model;
        for (int step = 0; step < 80; step++)
        {
            var state = new Vector<double>(Values(StateSize, step));
            var action = agent.SelectAction(state, training: true);
            agent.StoreExperience(state, action, action[0] > action[1] ? 0.01 : -0.01, new Vector<double>(Values(StateSize, step + 1)), step % 20 == 19);
            agent.TrainOnExperiences();
        }
    }

    // The greedy action of 20 states, and the learned temperature of SAC.
    private static double[] Act(object model)
    {
        var agent = (TradingAgentBase<double>)model;
        var answers = Enumerable.Range(0, 20).SelectMany(i => agent.SelectAction(new Vector<double>(Values(StateSize, 5000 + i)), training: false).ToArray()).ToList();
        if (agent.GetMetrics().TryGetValue("Alpha", out double alpha)) answers.Add(alpha);
        return answers.ToArray();
    }

    private static Case Agent(string name, Func<object> create) => new(name, create, Trade, Act);

    private static Case Net(string name, Func<object> create, int inputs, int outputs) => new(name, create,
        model =>
        {
            for (int step = 0; step < 3; step++) ((NeuralNetworkBase<double>)model).Train(Table(8, inputs, step), Table(8, outputs, 100 + step));
        },
        model => ((NeuralNetworkBase<double>)model).Predict(Table(4, inputs, 5000)).ToArray());

    private static readonly Case[] All =
    {
        Agent("FinancialDQNAgent", () => new FinancialDQNAgent<double>(Network(StateSize, Actions), Plain(new TradingAgentOptions<double>()))),
        Agent("FinancialPPOAgent", () => new FinancialPPOAgent<double>(Network(StateSize, Actions), Network(StateSize, 1), Plain(new TradingAgentOptions<double>()))),
        Agent("FinancialA2CAgent", () => new FinancialA2CAgent<double>(Network(StateSize, Actions), Network(StateSize, 1), Plain(new TradingAgentOptions<double>()))),
        Agent("FinancialSACAgent", () => new FinancialSACAgent<double>(Network(StateSize, 2 * Actions), Network(StateSize + Actions, 1), Plain(new TradingAgentOptions<double>()))),
        Agent("MarketMakingAgent", () => new MarketMakingAgent<double>(Network(StateSize, Actions), Plain(new MarketMakingOptions<double> { MaxInventory = 100 }))),
        Net("NeuralVaR", () => new NeuralVaR<double>(Network(10, 1), new NeuralVaROptions<double> { NumFeatures = 10 }), 10, 1),
        Net("NeuralCVaR", () => new NeuralCVaR<double>(), 10, 1),
        Net("NeuralStressTest", () => new NeuralStressTest<double>(), 10, 10),
        Net("TabTransformer", () => new TabTransformer<double>(), 50, 1),
        Net("BlackLittermanNeural", () => new BlackLittermanNeural<double>(), 10, 20),
        new("HarRvModel", () => new HarRvModel<double>(),
            model => ((HarRvModel<double>)model).Train(new Matrix<double>(Rows(60, 3, 1)), new Vector<double>(Values(60, 2))),
            model => ((HarRvModel<double>)model).Predict(new Matrix<double>(Rows(10, 3, 3))).ToArray()),
    };

    private static double[,] Rows(int rows, int columns, int salt)
    {
        double[] values = Values(rows * columns, salt);
        var table = new double[rows, columns];
        for (int i = 0; i < values.Length; i++) table[i / columns, i % columns] = Math.Abs(values[i]);
        return table;
    }

    private static object? Call(object model, string method, params object[] given)
    {
        try { return model.GetType().GetMethod(method, given.Select(g => g.GetType()).ToArray())!.Invoke(model, given); }
        catch (TargetInvocationException problem) when (problem.InnerException is not null) { throw problem.InnerException; }
    }

    public static int Run(bool save, string folder, string[]? wanted)
    {
        Directory.CreateDirectory(folder);
        string results = Path.Combine(folder, save ? "save-others.tsv" : "load-others.tsv");
        File.WriteAllText(results, "model\tresult\n");
        foreach (var one in All.Where(c => wanted is null || wanted.Contains(c.Name)))
        {
            string result, file = Path.Combine(folder, one.Name + ".bin"), told = Path.Combine(folder, one.Name + ".answers");
            try { result = save ? Save(one, file, told) : Load(one, file, told); }
            catch (Exception problem) { result = $"ERROR\t{problem.GetType().Name}: {problem.Message.Replace('\n', ' ').Replace('\r', ' ')}"; }
            File.AppendAllText(results, $"{one.Name}\t{result}\n");
            Console.WriteLine($"{one.Name}\t{result}");
        }

        return 0;
    }

    private static string Save(Case one, string file, string told)
    {
        object model = one.Create();
        one.Train(model);
        File.WriteAllBytes(file, (byte[])Call(model, "Serialize")!);
        File.WriteAllLines(told, one.Answer(model).Select(v => v.ToString("R")));
        return "saved";
    }

    private static string Load(Case one, string file, string told)
    {
        if (!File.Exists(file)) return "no file";
        object model = one.Create();
        try { Call(model, "Deserialize", File.ReadAllBytes(file)); }
        catch (Exception refusal) { return $"refused\t{refusal.GetType().Name}: {refusal.Message.Replace('\n', ' ').Replace('\r', ' ')}"; }
        double[] then = File.ReadAllLines(told).Select(double.Parse).ToArray(), now = one.Answer(model);
        if (then.Length != now.Length) return $"DIFFERENT\t{then.Length} values then, {now.Length} now";
        // The learned temperature of SAC is the last value: a part of its state, not of its answers.
        int state = model is TradingAgentBase<double> agent && agent.GetMetrics().ContainsKey("Alpha") ? 1 : 0;
        double[] gaps = then.Zip(now, (p, q) => Math.Abs(p - q)).ToArray();
        double answers = gaps.Take(gaps.Length - state).Max(), inner = gaps.Skip(gaps.Length - state).Append(0).Max();
        string gapsTold = "largest gap of the answers " + answers.ToString("G4")
            + (state > 0 ? $", of the temperature {inner:G4} ({then[^1]:R} then, {now[^1]:R} now)" : "");
        if (!(answers <= 1e-9)) return "DIFFERENT\t" + gapsTold;
        if (!(inner <= 1e-9)) return "same answers, DIFFERENT state\t" + gapsTold;
        one.Train(model);
        return "same answers\t" + gapsTold + ", trains on";
    }
}
